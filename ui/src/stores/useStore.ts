import { webMediaSource, type WebMediaAsset } from '../api/webMedia'
import { galleryOutput, galleryOutputIsOlder, outputIdentity } from '../lib/galleryIdentity'
import { announceMaestroEvent } from '../lib/notifications'
import { create } from 'zustand'
import {
  defaultVisibilityForScope, defaultVisibilityOverrides,
  enabledModelsInScope, getModelVisibilityScope, isModelEnabledInScope,
  normalizeModelVisibilityOverrides, type ModelVisibilityOverrides, type ModelVisibilityScope,
} from '../lib/modelVisibility'
import { isDirectorRenderChild } from '../lib/directorJobs'
import { captureGenerationDetails } from '../lib/generationDetails'
import type { LoraAccelerationFilter } from '../lib/loraAcceleration'
import { isFishSpeechArchitecture } from '../lib/fishSpeech'
import { loadSpeechWriterPreferences, saveSpeechWriterPreferences, speechWriterPreferences } from '../lib/speechWriter'
import {
  directorGalleryGroupKey,
  flattenDirectorGalleryOutputs,
  removeDirectorGalleryTake,
  type DirectorGalleryGroups,
} from '../lib/directorGalleryGroups'
import { directorH3SlaEnabled, directorH3VedaEnabled, normalizeH3Attention } from '../lib/h3Attention'
import {
  modelOptionsForSelectedModel,
  sanitizeH3VaeUpsampling,
} from '../lib/h3VaeUpsampling'
import { kreaModeReason, hasKreaPlacement, indexKreaVariants, kreaSource, isNativeKreaEdit, isKreaIdentityEdit, normalizeKreaIdentitySettings, type KreaIdentitySettings } from '../lib/kreaIdentityControls'
import type { EditorAIRoundTripTool, MiniMaxH3VideoAudioRole, SavedOmniCharacter, TtsVoice } from '../types'
import { applyTtsVoices, ttsAudioModeForCount, ttsCharacterEnhancePrompt, ttsSpeakingVoiceCount, ttsVoiceLimit, ttsVoicePaths } from '../lib/ttsVoices'
import { vigglePreparationKey, viggleSourceReady, viggleTimeline } from '../lib/viggle'
import { isKandinskyImageSrMethod, isKandinskyVideoSrMethod, normalizeKandinskyCreativity } from '../lib/kandinskySr'
import { DEFAULT_AVATAR_SPEAKER_LOCATIONS, isLongCatAvatarModel, isMultiSpeakerAvatarModel, parseAvatarSpeakerRegions } from '../lib/avatarWorkflow'
import { TITLE_MODEL } from '../editor/editorAnimatedTitles'
import type { GenerateParams, OutputFile, MediaFilter, AspectRatio, ResolutionPreset, ScailResolutionProfile, GenerationJob, ModelFamily, ModelDef, GenerationMode, StudioVideoWorkflow, StudioVideoCreateRoute, StudioVideoEffectiveCreateRoute, StudioImageWorkflow, ModelOptions, SystemConfig, SettingsTab, OutputMetadata, MultiClip, ServicesConfig, LlmStatus, LlmModelOption, AudioAnalysisResult, PlannedClip, ClipPlan, DirectorClipImage, DirectorImageGenProgress, SpeakerMapping, DirectorSkill, DirectorShotImageGuidance, ShortFilmCharacter, ShortFilmPath, CivitAIModel, CivitAIDownload, PipelineListItem, PipelineClipState, PipelineRepairState, SavedPipelineState, DirectorQueueState, SystemDetectResponse, SystemStats, RecastCharacterMapping, RepaintRegionMapping, H3WindowPlan, MiniMaxH3Reference, AppMode } from '../types'
import * as api from '../api/client'
import { activeImageEditSession, imageEditAssetPath, imageEditReferenceNotes, readStudioImageEditReceipt, useStudioImageEdit, type StudioImageEditMask, type StudioImageEditReceipt } from './useStudioImageEdit'
import { applyThemePrefs, getStoredPrefs, type FamilyId, type ThemeMode, type ThemePrefs } from '../lib/theme'
import {
  clearPikaFlexCacheSettings,
  effectiveH3OmniSequenceFrames,
  h3MaximumFrames,
  isPikaFlexModelType,
  isPikaFlexSinglePass,
  h3TimelineFrames,
  supportsH3ExtendedDuration,
  h3WindowOverrideKey,
  h3OmniSequenceWindowCount,
  h3SlidingWindowCount,
  normalizeH3ClipFrames,
  normalizeH3ClipFrameSchedule,
  normalizeH3NativeFrames,
  recommendedH3PassProfile,
  recommendedH3OmniSequenceProfile,
} from '../lib/h3Memory'
import {
  continuationFirstWindowFrames,
  durationWindowPlan,
  wholeWindowDuration,
} from '../lib/durationPlanning'
import {
  isH3RollingFramesTimeline,
  h3SlidingWindowPlanMatchesTiming,
  normalizeH3TimelineFramesForSubmission,
  normalizeSlidingWindowFrames,
  normalizeSlidingWindowOverlap,
  resolveH3StoryboardDiscardFrames,
} from '../lib/h3WindowTiming'

const CIVIT_DOWNLOAD_POLL_MS = 2000
const CIVIT_DOWNLOAD_COMPLETED_VISIBLE_MS = 30_000
let _civitDownloadPollTask: Promise<void> | null = null
let _civitDownloadPollController: AbortController | null = null
let _civitDownloadPollRequested = false
const _civitRefreshedCheckpointDownloads = new Set<string>()
let _civitSearchSeq = 0
let _civitDetailSeq = 0
const DIRECTOR_REPAIR_POLL_MS = 2000
const DIRECTOR_REPAIR_ACTIVE = new Set(['queued', 'running', 'cancelling'])
const DIRECTOR_PIPELINE_ACTIVE = new Set(['running', 'paused'])
const EDITOR_AI_ROUND_TRIP_STORAGE_KEY = 'maestro-editor-ai-round-trip-v1'
const PIKA_FLEX_STALE_SEQUENCE_FIELDS = [
  'minimax_h3_sequence_clip_frames',
  'minimax_h3_sequence_continuity',
  'minimax_h3_sequence_memory_override',
  'minimax_h3_sequence_prompt_mode',
  'minimax_h3_window_storyboard',
  'h3_window_prompts',
  'h3_window_plan_signature',
  'h3_window_plan',
  '_h3_window_plan_reviewed',
  '_reviewed_h3_runtime_geometry',
  'per_clip_frames',
  'per_clip_minimax_h3_references',
  'per_clip_output_frames',
  'multi_clip_concat_audio',
  '_omni_sequence_continuity',
  '_omni_sequence_target_frames',
] as const

function hasPikaFlexStaleSequenceFields(params: GenerateParams): boolean {
  const values = params as unknown as Record<string, unknown>
  return params.multi_prompts_gen_type !== 2
    || PIKA_FLEX_STALE_SEQUENCE_FIELDS.some(key => values[key] !== undefined && values[key] !== null)
}

function clearPikaFlexSequenceFields(params: object): void {
  const values = params as unknown as Record<string, unknown>
  values.multi_prompts_gen_type = 2
  values.minimax_h3_multi_window = false
  values.minimax_h3_reference_sequence = false
  values.minimax_h3_extended_duration = false
  values.sliding_window_memory_override = false
  for (const key of PIKA_FLEX_STALE_SEQUENCE_FIELDS) delete values[key]
}

type EditorOperationSubmission = {
  _editor_operation_id: string
  _client_submission_id: string
  workspace: string
}

function _editorOperationSubmission(
  tool: EditorAIRoundTripTool,
): EditorOperationSubmission | undefined {
  if (typeof window === 'undefined') return undefined
  try {
    const operation = JSON.parse(window.sessionStorage.getItem(EDITOR_AI_ROUND_TRIP_STORAGE_KEY) || 'null')
    if (
      !operation
      || !['armed', 'queued', 'running'].includes(operation.status)
      || operation.tool !== tool
      || !operation.id
      || !operation.clientSubmissionId
      || !operation.workspace
    ) return undefined
    return {
      _editor_operation_id: String(operation.id),
      _client_submission_id: String(operation.clientSubmissionId),
      workspace: String(operation.workspace),
    }
  } catch {
    return undefined
  }
}

function _failEditorOperationSubmission(tool: EditorAIRoundTripTool, error: string): void {
  const submission = _editorOperationSubmission(tool)
  if (!submission) return
  void api.transitionEditorOperation(submission._editor_operation_id, {
    client_submission_id: submission._client_submission_id,
    status: 'failed',
    error,
  }).catch(() => undefined)
}

type DirectorRepairPoll = {
  operationId: string
  timer: number | null
}
const _directorRepairPolls = new Map<string, DirectorRepairPoll>()
const _directorRepairDiscoveries = new Map<string, object>()
let _directorStructureRequestToken = 0
let _dashboardPipelineLoadToken = 0
let _dashboardPipelineListLoadToken = 0
let _directorPipelineAttachToken = 0
let _directorPipelineReconnectAttempted = false
let _directorPipelinePollToken = 0
let _jobsReconnectTask: Promise<void> | null = null

const GENERATION_JOB_STATUS_POLL_MS = 2000

function _startGenerationJobStatusPolling(
  isActive: () => boolean,
  poll: () => Promise<void>,
): () => void {
  let stopped = false
  let inFlight = false
  let foregroundPollPending = false
  let interval: ReturnType<typeof setInterval> | null = null

  const stop = () => {
    if (stopped) return
    stopped = true
    if (interval !== null) clearInterval(interval)
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }

  const run = async () => {
    if (stopped) return
    if (!isActive()) {
      stop()
      return
    }
    if (inFlight) return

    inFlight = true
    try {
      await poll()
    } finally {
      inFlight = false
      if (foregroundPollPending) {
        foregroundPollPending = false
        if (!stopped && typeof document !== 'undefined' && document.visibilityState === 'visible') {
          triggerPoll()
        }
      }
    }
  }

  const triggerPoll = () => {
    void run().catch(error => console.error('Generation job status poll error:', error))
  }

  const onVisibilityChange = () => {
    if (typeof document === 'undefined' || document.visibilityState !== 'visible') return
    if (inFlight) {
      foregroundPollPending = true
      return
    }
    triggerPoll()
  }

  interval = setInterval(triggerPoll, GENERATION_JOB_STATUS_POLL_MS)
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onVisibilityChange)
  }
  return stop
}

let _h3WindowOverridesHydrated = false
let _h3WindowOverrideSaveTask: Promise<void> = Promise.resolve()
let _studioPreferencesHydrated = false
let _studioPreferencesSaveTask: Promise<void> = Promise.resolve()
let _directorMusicClipChanged = false
let _directorGpuLimitsChanged = false
let _enhancementDefaultChanged = false
let _imagePromptEnhancementSequence = 0
let nativeLoraStacks: Record<string, Record<string, number[]>> = {}
function rememberNativeLoras(state: AppState) {
  const id = state.params.model_type
  if (!isNativeKreaEdit(id) || !_studioPreferencesHydrated) return
  const stack = Object.fromEntries(state.params.activated_loras.map(name => [name, state.loraWeights[name] ?? [1]]))
  nativeLoraStacks = { ...nativeLoraStacks, [id]: stack }
  _persistStickyStudioPreferences(state)
}
function restoredLoras(stack: Record<string, number[]>) {
  return { activated_loras: Object.keys(stack), loras_multipliers: Object.values(stack).map(w => w.join(';')).join(' ') }
}
let kreaPickerRequest = 0
let _kreaIdentitySettingsChanged = false
const STUDIO_VIDEO_CREATE_ROUTE_KEY = 'maestro_studio_video_create_route_v1'

type StudioVideoRoutePreferences = {
  route: StudioVideoCreateRoute
  models: Partial<Record<StudioVideoEffectiveCreateRoute, string>>
}

function _loadStudioVideoRoutePreferences(): StudioVideoRoutePreferences {
  try {
    const parsed = JSON.parse(localStorage.getItem(STUDIO_VIDEO_CREATE_ROUTE_KEY) || '{}')
    return {
      // Creation-path controls were removed in v2. Media roles always own
      // routing now, so ignore any pinned route saved by an older UI.
      route: 'auto',
      models: parsed.models && typeof parsed.models === 'object' ? parsed.models : {},
    }
  } catch {
    return { route: 'auto', models: {} }
  }
}

function _saveStudioVideoRoutePreferences(preferences: StudioVideoRoutePreferences) {
  try {
    localStorage.setItem(STUDIO_VIDEO_CREATE_ROUTE_KEY, JSON.stringify(preferences))
  } catch { /* private browsing or blocked storage */ }
}

const _initialStudioVideoRoutePreferences = _loadStudioVideoRoutePreferences()

function _adaptiveEtaJobFields(status: api.ApiJobStatus): Partial<GenerationJob> {
  return {
    currentClip: status.current_clip,
    totalClips: status.total_clips,
    currentWindow: status.current_window,
    totalWindows: status.total_windows,
    windowEtaSeconds: status.window_eta_seconds,
    clipEtaSeconds: status.clip_eta_seconds,
    generationEtaSeconds: status.generation_eta_seconds,
    projectEtaSeconds: status.project_eta_seconds,
    secondsPerStep: status.seconds_per_step,
    windowCompletionAt: status.window_completion_at,
    clipCompletionAt: status.clip_completion_at,
    generationCompletionAt: status.generation_completion_at,
    projectCompletionAt: status.project_completion_at,
    etaConfidence: status.eta_confidence,
    etaBasis: status.eta_basis,
    etaHistorySamples: status.eta_history_samples,
    etaHistoryMatch: status.eta_history_match,
  }
}

function _previewJobFields(status: api.ApiJobStatus): Partial<GenerationJob> {
  if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
    return { preview: null, previewNotice: null, audioPreview: null }
  }
  const audio = status.audio_preview !== undefined ? { audioPreview: status.audio_preview } : {}
  if (status.preview !== undefined) {
    return {
      preview: status.preview,
      previewNotice: status.preview_notice ?? null,
      ...audio,
    }
  }
  if (status.preview_notice !== undefined) return { previewNotice: status.preview_notice, ...audio }
  // An older backend omits preview fields. Keep any current preview while
  // it is running, and let terminal state clear it even without the field.
  return audio
}

function _directorJobFields(status: api.ApiJobStatus): Partial<GenerationJob> {
  return {
    ...(status.director_pipeline_id !== undefined
      ? {directorPipelineId: status.director_pipeline_id}
      : {}),
    ...(status.director_detached_operation !== undefined
      ? {directorDetachedOperation: status.director_detached_operation}
      : {}),
  }
}

function _saveH3WindowOverrides(overrides: Record<string, number>) {
  _h3WindowOverrideSaveTask = _h3WindowOverrideSaveTask
    .catch(() => { /* a later save should still run */ })
    .then(async () => {
      await api.updateH3WindowOverrides(overrides)
    })
    .catch(error => {
      console.warn('Failed to save H3 window overrides:', error)
    })
}

type OutpaintAspect = 'source' | '16:9' | '9:16' | '1:1' | '4:3' | '3:4'

function _normalizeSlidingWindowOverlap(
  value: number,
  defaults?: Record<string, number> | null,
): number {
  return normalizeSlidingWindowOverlap(value, defaults)
}

const _OUTPAINT_ASPECT_RATIOS: Array<[Exclude<OutpaintAspect, 'source'>, number]> = [
  ['16:9', 16 / 9],
  ['9:16', 9 / 16],
  ['1:1', 1],
  ['4:3', 4 / 3],
  ['3:4', 3 / 4],
]

function _inferOutpaintAspect(width: number, height: number): OutpaintAspect | null {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null
  const ratio = width / height
  let nearest: Exclude<OutpaintAspect, 'source'> | null = null
  let nearestError = Number.POSITIVE_INFINITY
  for (const [aspect, target] of _OUTPAINT_ASPECT_RATIOS) {
    const relativeError = Math.abs(ratio - target) / target
    if (relativeError < nearestError) {
      nearest = aspect
      nearestError = relativeError
    }
  }
  // Grid alignment can move either dimension by several pixels. Four percent
  // safely recognizes those canvases without pretending an arbitrary ratio
  // is one of the six choices supported by the composer.
  return nearestError <= 0.04 ? nearest : null
}

function _repairNeedsPolling(repair: PipelineRepairState | null | undefined): boolean {
  return !!repair && DIRECTOR_REPAIR_ACTIVE.has(repair.status)
}

function _record(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}

function _stringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === 'string' && item.length > 0)
    : []
}

function _videoAudioRole(reference: MiniMaxH3Reference): MiniMaxH3VideoAudioRole {
  return reference.video_audio_role ?? (reference.include_audio === false ? 'ignore' : 'legacy')
}

function _omniEnhanceInventory(references: MiniMaxH3Reference[]): {
  imagePaths: string[]
  referenceContext?: string
} {
  let pictureIndex = 0
  let videoIndex = 0
  let audioIndex = 0
  const imagePaths: string[] = []
  const labelLines: string[] = []
  const savedCharacterMedia = new Map<string, { name: string; labels: string[] }>()
  const bindSavedCharacter = (reference: MiniMaxH3Reference, label: string) => {
    if (!reference.library_character_id) return
    const name = (reference.character_name || reference.role || 'Saved character').trim()
    const binding = savedCharacterMedia.get(reference.library_character_id) ?? { name, labels: [] }
    binding.labels.push(label)
    savedCharacterMedia.set(reference.library_character_id, binding)
  }

  for (const reference of references) {
    const note = (reference.role || reference.filename || 'reference').trim()
    if (reference.type === 'audio') {
      const intent = reference.audio_intent ?? 'voice'
      if (intent === 'drive') {
        labelLines.push(`Exact target soundtrack: ${note}; intent=AUDIO REUSE / PERFORMANCE DRIVER; retention=fully_preserved; preserve its waveform and audible timeline exactly and synchronize visible action and lip movement to it; this is target conditioning rather than a numbered Omni audio reference`)
      } else if (intent === 'sound') {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=SOUND EFFECT REFERENCE; retention=reference; use only as timbre guidance to generate the explicitly requested sound effect attached to its named action; reuse the clip from its beginning in each window; do not play, copy, or loop its waveform or words; do not treat it as voice identity, music, or a performance driver; synchronize the effect to its requested action rather than the recording’s original timing`)
      } else if (intent === 'style') {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=AUDIO REFERENCE; retention=weak_reference; borrow only rhythm/style/texture and do not copy the source signal or words`)
      } else {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=VOICE REFERENCE; retention=reference; use vocal identity/timbre/emotion/delivery for new scripted dialogue without copying source words, timing, waveform, room tone, reverberation, echo, background noise, microphone coloration, or source spatial acoustics; render the voice acoustically inside the target environment`)
        bindSavedCharacter(reference, label)
      }
    } else if (reference.type === 'image') {
      const label = `<Picture ${++pictureIndex}>`
      if (reference.image_intent === 'object') {
        labelLines.push(`${label}: object design reference for ${note}; intent=OBJECT REFERENCE; image_intent=object; retention=fully_preserved; preserve the object's design, shape, proportions, materials, colors, and visible details from this Picture; ignore its source scene, framing, background, and pose; follow the prompt for placement, scale, action, and count`)
      } else {
        labelLines.push(`${label}: visual identity/appearance reference for ${note}; retention=reference for identity only; do not reproduce its background, framing, composition, or pose`)
        bindSavedCharacter(reference, label)
      }
      if (reference.path) imagePaths.push(reference.path)
    } else {
      const nextVideoIndex = videoIndex + 1
      const audioRole = _videoAudioRole(reference)
      const hasSoundtrack = Boolean(reference.has_audio || reference.audio_path)
      if (audioRole === 'legacy' && hasSoundtrack) {
        labelLines.push(`<Audio ${++audioIndex}>: soundtrack paired with <Video ${nextVideoIndex}>; intent=AUDIO REUSE / PERFORMANCE DRIVER; retention=partially_copy; preserve its audible timeline and synchronize action to it`)
      } else if (audioRole === 'drive') {
        labelLines.push(`Exact target soundtrack from <Video ${nextVideoIndex}>: ${note}; intent=AUDIO REUSE / PERFORMANCE DRIVER; retention=fully_preserved; preserve its waveform and audible timeline exactly and synchronize visible action and lip movement to it; this is target conditioning rather than a numbered Omni audio reference`)
      } else if (audioRole === 'voice') {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=VOICE REFERENCE; retention=reference; reuse vocal identity/timbre/emotion/delivery for new dialogue without copying source words or timing, waveform, room tone, reverberation, echo, background noise, microphone coloration, or source spatial acoustics; render the voice acoustically inside the target environment`)
        bindSavedCharacter(reference, label)
      } else if (audioRole === 'style') {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=AUDIO REFERENCE; retention=weak_reference; borrow only rhythm/style/texture across the source timeline and do not copy the source signal or words`)
      } else if (audioRole === 'sound') {
        const label = `<Audio ${++audioIndex}>`
        labelLines.push(`${label}: ${note}; intent=SOUND EFFECT REFERENCE; retention=reference; use only as timbre guidance to generate the explicitly requested sound effect attached to its named action; reuse the clip from its beginning in each window; do not play, copy, or loop its waveform or words; synchronize the effect to its requested action rather than the recording’s original timing`)
      }
      videoIndex = nextVideoIndex
      const label = `<Video ${videoIndex}>`
      if (reference.video_intent === 'character') {
        labelLines.push(`${label}: identity, appearance, and characteristic-motion evidence for ${note}; compile it into that character's Subject; reject its source background, framing, camera, edit rhythm, opening frame, and action`)
        bindSavedCharacter(reference, label)
      } else if (reference.video_intent === 'scene') {
        labelLines.push(`${label}: environment, lighting, and scene-continuity reference for ${note}; do not copy incidental people as target identities`)
      } else {
        labelLines.push(`${label}: motion/camera/scene/timing reference for ${note}`)
      }
    }
  }

  const savedCharacterLines = Array.from(savedCharacterMedia.values()).map((binding, index) => {
    const subjectLabel = `<Subject ${index + 1}>`
    return (
      `Saved character "${binding.name}" is exactly ${subjectLabel}: `
      + `${binding.labels.join(' + ')} all define this one stable character. `
      + `Whenever the user names ${binding.name}, use ${subjectLabel}. Subject numbering follows `
      + `this reference inventory, while speaker IDs are assigned independently in first-vocal-event order. `
      + `Bind every listed voice Audio to this Subject and its event-ordered speaker ID. Do not create another Subject for `
      + 'a repeated media label, do not renumber this mapping, and do not emit an @ token.'
    )
  })
  const referenceContext = [...savedCharacterLines, ...labelLines].join('\n')
  return { imagePaths, referenceContext: referenceContext || undefined }
}

function _directorLoraState(value: unknown) {
  const source = _record(value)
  return {
    activated_loras: _stringArray(source.activated_loras),
    loras_multipliers: typeof source.loras_multipliers === 'string'
      ? source.loras_multipliers : '',
    loraWeights: _record(source.loraWeights) as Record<string, number[]>,
    availableLoras: _stringArray(source.availableLoras),
  }
}

function _assetName(path: string | null | undefined, fallback: string): string {
  const normalized = String(path || '').replace(/\\/g, '/')
  return normalized.split('/').filter(Boolean).pop() || fallback
}

function _directorAssetItem(
  manifest: Record<string, unknown>,
  key: string,
  index?: number,
): Record<string, unknown> {
  const raw = manifest[key]
  const value = index == null
    ? raw
    : Array.isArray(raw) ? raw[index] : undefined
  return _record(value)
}

function _directorServePath(
  manifest: Record<string, unknown>,
  key: string,
  fallbackPath?: string | null,
  index?: number,
): string | null {
  const item = _directorAssetItem(manifest, key, index)
  const served = typeof item.serve_path === 'string' ? item.serve_path : ''
  if (served) return served
  // Legacy projects usually stored a plain workspace filename. Absolute
  // filesystem paths are deliberately reduced to their basename because the
  // file endpoint never accepts arbitrary host paths.
  return fallbackPath ? _assetName(fallbackPath, '') || null : null
}

async function _loadDirectorImageFile(
  servePath: string | null,
  displayName: string,
): Promise<File | null> {
  if (!servePath) return null
  try {
    const response = await fetch(api.getFileUrl(servePath), { cache: 'no-store' })
    if (!response.ok) return null
    const blob = await response.blob()
    return new File([blob], displayName, { type: blob.type || 'image/png' })
  } catch {
    return null
  }
}

function _stopDirectorRepairPoll(pid: string): void {
  const poll = _directorRepairPolls.get(pid)
  if (poll?.timer != null) window.clearTimeout(poll.timer)
  _directorRepairPolls.delete(pid)
}

function _downloadTimestampMs(value: number | null | undefined): number | null {
  const timestamp = Number(value)
  if (!Number.isFinite(timestamp) || timestamp <= 0) return null
  return timestamp < 1_000_000_000_000 ? timestamp * 1000 : timestamp
}

function _downloadNeedsPolling(download: CivitAIDownload, now: number): boolean {
  if (download.status === 'downloading' || download.status === 'cancelling') return true
  if (download.status !== 'completed') return false
  const completedAt = _downloadTimestampMs(download.completed_at)
  return completedAt !== null && now - completedAt < CIVIT_DOWNLOAD_COMPLETED_VISIBLE_MS
}

function _waitForDownloadPoll(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    if (signal.aborted) {
      resolve()
      return
    }
    const timer = window.setTimeout(done, ms)
    function done() {
      window.clearTimeout(timer)
      signal.removeEventListener('abort', done)
      resolve()
    }
    signal.addEventListener('abort', done, { once: true })
  })
}

// Vite can replace this module without a full page unload. Abort the old
// async loop so HMR never leaves an orphaned polling timer behind.
if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    _civitDownloadPollController?.abort()
    _civitDownloadPollController = null
    _civitDownloadPollTask = null
    _civitDownloadPollRequested = false
    _civitRefreshedCheckpointDownloads.clear()
    for (const pid of _directorRepairPolls.keys()) {
      _stopDirectorRepairPoll(pid)
    }
    _directorRepairDiscoveries.clear()
  })
}

// --- LocalStorage persistence for per-mode settings ---
const STORAGE_KEY = 'maestro_mode_settings'

// Persistence schema version. Bump when changing the LoRA-key strategy or
// adding fields that need migration. Currently:
//   v1: savedLoraPerMode is keyed by lora_id (e.g. `civitai:12345`) instead
//       of filename, so settings survive LoRA version bumps. A snapshot of
//       lora_id → filename at save time is embedded for fast load-time
//       translation; reconciliation against the fresh map (fetched from
//       /api/v1/loras/installed) happens after boot in `loadModels()`.
const _PERSIST_VERSION = 1

type LoraModeBlob = { activated_loras: string[]; loras_multipliers: string; loraWeights: Record<string, number[]>; availableLoras: string[] }

/** Per-mode params snapshot stored in localStorage. Holds whatever
 *  GenerateParams the user had set in that mode, plus a couple of
 *  top-level store fields (filmGrain*) that conceptually belong to
 *  the mode but live outside `params`. Each mode keeps its own
 *  complete snapshot so settings don't leak between modes — this
 *  fixed bugs where e.g. `repeat_generation: 10` set in image mode
 *  would queue up 10 videos when the user switched to video mode,
 *  or `video_prompt_type: 'KFI'` (frames injection) would persist
 *  on a mode where it didn't apply. Partial<GenerateParams> because
 *  the user almost never sets every field. */
type SavedModeParams = Partial<GenerateParams> & {
  filmGrainIntensity?: number
  filmGrainSaturation?: number
  /** Top-level store field (NOT in GenerateParams), saved per-mode so
   *  audio's 600/1800 slider.max doesn't leak into video on mode switch.
   *  See setGenerationMode for the save/restore wiring. */
  durationSeconds?: number
}

function _snapshotModeParams(params: GenerateParams): SavedModeParams {
  const snapshot: SavedModeParams = { ...params }
  delete snapshot.model_type
  delete snapshot.prompt
  delete snapshot.activated_loras
  delete snapshot.loras_multipliers
  return snapshot
}

function _restoreModeParams(snapshot?: SavedModeParams): Partial<GenerateParams> {
  const restored: SavedModeParams = { ...(snapshot || {}) }
  delete restored.filmGrainIntensity
  delete restored.filmGrainSaturation
  delete restored.durationSeconds
  return restored
}

interface PersistedModeSettings {
  generationMode: GenerationMode
  selectedModelPerMode: Partial<Record<GenerationMode, string>>
  savedParamsPerMode: Partial<Record<GenerationMode, SavedModeParams>>
  /** Runtime shape (filename-keyed). The on-disk shape is lora_id-keyed
   *  starting with v1; the persistence layer translates transparently. */
  savedLoraPerMode: Partial<Record<GenerationMode, LoraModeBlob>>
  /** Per-mode main prompt (lyrics in audio mode). Tracked separately from
   *  the params snapshot in memory. Still written for shape stability but
   *  NO LONGER rehydrated on boot — a refresh starts with a clean prompt
   *  (see the partial-hydration note in loadModels). */
  savedPromptPerMode?: Partial<Record<GenerationMode, string>>
  /** Small UI choices that intentionally survive a full restart. Working
   *  prompts, media, seeds, LoRAs, and general Advanced values do not. */
  studioVideoWorkflow?: StudioVideoWorkflow
  studioImageWorkflow?: StudioImageWorkflow
  audioSubMode?: import('../types').AudioSubMode
  selectedModelPerAudioSubMode?: Partial<Record<import('../types').AudioSubMode, string>>
  inferenceStepsPerModel?: Record<string, number>
  kreaIdentitySettingsPerModel?: Record<string, KreaIdentitySettings>
  enhanceOnGenerationDefault?: boolean
  h3OptimizationPreferences?: {
    override_attention?: '' | 'sol' | 'sla' | 'veda' | 'sdpa' | 'sage2'
    skip_steps_cache_type?: '' | 'first_block'
    skip_steps_multiplier?: number
    skip_steps_start_step_perc?: number
  }
  /** Snapshot of lora_id → filename captured at last save. Returned by
   *  `_loadSettings` for use in mid-session reconciliation when the fresh
   *  lora map arrives, so we can rewrite filenames that changed since save. */
  _loraFilenameSnapshot?: Record<string, string>
}

/** Build a lora_id-keyed copy of a single LoraModeBlob using filename → lora_id.
 *
 *  Multi-version disambiguation: if two filenames in the same blob share a
 *  lora_id (e.g. user keeps v1 + v2 of the same CivitAI model on disk for
 *  A/B testing), use a `{lora_id}#{filename}` suffix for the collision so
 *  each file's settings persist independently. Without this, the second
 *  file's loraWeights overwrite the first's via Object.fromEntries, and
 *  cross-session A/B silently loses one version's weights. */
function _modeBlobToLoraIdKeyed(
  m: LoraModeBlob,
  filenameToLoraId: Record<string, string>
): LoraModeBlob {
  const baseId = (fname: string) => filenameToLoraId[fname] || `local:${fname}`
  // Detect collisions across the whole blob: count how many filenames in
  // (activated_loras ∪ loraWeights ∪ availableLoras) map to each base id.
  const idCounts: Record<string, number> = {}
  const seen = new Set<string>([
    ...(m.activated_loras || []),
    ...Object.keys(m.loraWeights || {}),
    ...(m.availableLoras || []),
  ])
  for (const fname of seen) {
    const bid = baseId(fname)
    idCounts[bid] = (idCounts[bid] || 0) + 1
  }
  const id = (fname: string): string => {
    const bid = baseId(fname)
    return (idCounts[bid] || 0) > 1 ? `${bid}#${fname}` : bid
  }
  return {
    ...m,
    activated_loras: (m.activated_loras || []).map(id),
    loraWeights: Object.fromEntries(
      Object.entries(m.loraWeights || {}).map(([fname, w]) => [id(fname), w])
    ),
    availableLoras: (m.availableLoras || []).map(id),
  }
}

/** Reverse: lora_id-keyed blob → filename-keyed using lora_id → filename map.
 *
 *  Disambiguated keys (`{loraId}#{filename}`) carry the filename in the
 *  suffix — extract it directly so multi-version A/B state round-trips
 *  losslessly. */
function _modeBlobToFilenameKeyed(
  m: LoraModeBlob,
  loraIdToFilename: Record<string, string>
): LoraModeBlob {
  const fname = (id: string): string => {
    const hashIdx = id.indexOf('#')
    if (hashIdx > 0) return id.slice(hashIdx + 1)
    return loraIdToFilename[id] || (id.startsWith('local:') ? id.slice(6) : id)
  }
  return {
    ...m,
    activated_loras: (m.activated_loras || []).map(fname),
    loraWeights: Object.fromEntries(
      Object.entries(m.loraWeights || {}).map(([id, w]) => [fname(id), w])
    ),
    availableLoras: (m.availableLoras || []).map(fname),
  }
}

/**
 * Persist mode settings. The on-disk shape is lora_id-keyed (so that
 * filename changes from LoRA version bumps are transparent on reload),
 * with an embedded `_loraFilenameSnapshot` so the next load can translate
 * back to filenames immediately without waiting for the fresh map.
 *
 * If no map is provided (e.g. very early in boot before /installed has
 * returned), we skip translation and write the legacy filename-keyed shape
 * with no version flag. The next save with a populated map will upgrade it.
 */
/** Fields in SavedModeParams that hold file paths or per-gen ephemeral
 *  inputs which should NEVER persist across browser sessions. Persisting
 *  these caused the "ghost reference" bug: on page reload the cached
 *  paths would rehydrate from localStorage and the next generation
 *  would submit them, so users would silently get image-to-image edits
 *  against stale uploads they no longer had selected. Same pattern hit
 *  frame-injection positions in LTX-2 video mode and audio guide refs
 *  in TTS modes.
 *
 *  Rule of thumb: anything pointing to a path under app/uploads/ or any
 *  ephemeral per-job input belongs here. Anything the user genuinely
 *  wants remembered (model settings, slider values, video_prompt_type
 *  letter codes, etc.) stays out of this list and continues to persist.
 *
 *  Workaround for users on a Maestro version before this fix: use a
 *  private/incognito browser window (skips localStorage rehydration).
 */
const EPHEMERAL_PARAM_FIELDS: ReadonlyArray<keyof SavedModeParams> = [
  'image_start',
  'image_end',
  'image_refs',
  'image_guide',
  'image_mask',
  'video_guide',
  '_viggle_edited_frame',
  '_viggle_source_seconds',
  '_viggle_source_info',
  '_viggle_frame_seconds',
  '_viggle_trim_start',
  '_viggle_trim_end',
  'viggle_character',
  '_viggle_prepared',
  '_viggle_prepare_only',
  'video_mask',
  'video_source',
  'audio_guide',
  'audio_guide2',
  'audio_guide3',
  'audio_guide4',
  'audio_guide5',
  'audio_guide6',
  'frames_positions',
]

function _stripEphemeralParams(perMode: Partial<Record<GenerationMode, SavedModeParams>>): Partial<Record<GenerationMode, SavedModeParams>> {
  const cleaned: Partial<Record<GenerationMode, SavedModeParams>> = {}
  for (const [mode, params] of Object.entries(perMode || {})) {
    if (!params) continue
    const copy: SavedModeParams = { ...params }
    for (const field of EPHEMERAL_PARAM_FIELDS) {
      delete copy[field]
    }
    // Gallery title settings are a one-shot restore instruction. The title
    // composer persists its own draft; stale mode snapshots must not revive it.
    delete copy._studio_title_settings
    // The "T" temporal-alignment flag only means something alongside a
    // video_source — which is ephemeral-stripped above. Persisting a lone
    // "T" produced a ghost Advanced badge (counts as an active process
    // choice while displaying as nothing). Strip it on the way in AND out
    // so existing users' stale snapshots heal on next load. Only a TRAILING
    // "T" is the flag — an internal "T" is the depth_temporal control letter
    // (TVG/PTVG/TEVG) and a global strip silently downgraded those to plain
    // pose/spatial, so use /T$/.
    if (typeof copy.video_prompt_type === 'string' && copy.video_prompt_type.endsWith('T')) {
      copy.video_prompt_type = copy.video_prompt_type.replace(/T$/, '')
    }
    cleaned[mode as GenerationMode] = copy
  }
  return cleaned
}

function _saveSettings(
  state: PersistedModeSettings,
  filenameToLoraId?: Record<string, string>,
  allowTitleContext = false,
) {
  // While Titles borrows the video controls, ordinary per-mode saves must
  // keep writing the stashed Frames/References/Avatar context. The sticky
  // navigation save opts in explicitly and supplies that stashed state.
  if (_titleGenerationContextActive && !allowTitleContext) return
  try {
    // Older save call sites intentionally pass only the core per-mode state.
    // Preserve the explicitly sticky UI fields already on disk so a later
    // LoRA/model save cannot accidentally erase them.
    let previous: Partial<PersistedModeSettings> = {}
    try {
      previous = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}')
    } catch { /* malformed legacy storage is replaced below */ }
    const sticky = {
      studioVideoWorkflow: state.studioVideoWorkflow ?? previous.studioVideoWorkflow,
      studioImageWorkflow: state.studioImageWorkflow ?? previous.studioImageWorkflow,
      audioSubMode: state.audioSubMode ?? previous.audioSubMode,
      selectedModelPerAudioSubMode: state.selectedModelPerAudioSubMode ?? previous.selectedModelPerAudioSubMode,
      inferenceStepsPerModel: state.inferenceStepsPerModel ?? previous.inferenceStepsPerModel,
      kreaIdentitySettingsPerModel: state.kreaIdentitySettingsPerModel ?? previous.kreaIdentitySettingsPerModel,
      enhanceOnGenerationDefault: state.enhanceOnGenerationDefault ?? previous.enhanceOnGenerationDefault,
      h3OptimizationPreferences: state.h3OptimizationPreferences ?? previous.h3OptimizationPreferences,
    }
    // Strip file-bearing / ephemeral fields BEFORE serializing so they
    // never round-trip through localStorage. The in-memory store keeps
    // them for the current session; only the persisted snapshot is
    // pruned. See EPHEMERAL_PARAM_FIELDS comment for the full rationale.
    const sanitizedParamsPerMode = _stripEphemeralParams(state.savedParamsPerMode || {})

    if (filenameToLoraId && Object.keys(filenameToLoraId).length > 0) {
      // Translate savedLoraPerMode → lora_id keys
      const translatedPerMode: Partial<Record<GenerationMode, LoraModeBlob>> = {}
      for (const [mode, m] of Object.entries(state.savedLoraPerMode || {})) {
        if (m) translatedPerMode[mode as GenerationMode] = _modeBlobToLoraIdKeyed(m, filenameToLoraId)
      }
      // Snapshot: lora_id → filename (so load can translate back instantly)
      const snapshot: Record<string, string> = {}
      for (const [fname, id] of Object.entries(filenameToLoraId)) snapshot[id] = fname
      const payload = {
        _version: _PERSIST_VERSION,
        _loraFilenameSnapshot: snapshot,
        generationMode: state.generationMode,
        selectedModelPerMode: state.selectedModelPerMode,
        savedParamsPerMode: sanitizedParamsPerMode,
        savedLoraPerMode: translatedPerMode,
        savedPromptPerMode: state.savedPromptPerMode,
        ...sticky,
      }
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload))
    } else {
      // No map yet — write legacy filename-keyed shape, no version. Will be
      // upgraded on next save with a populated map. Still apply the ephemeral
      // strip on the way out.
      const sanitizedState = {
        ...state,
        ...sticky,
        savedParamsPerMode: sanitizedParamsPerMode,
      }
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitizedState))
    }
  } catch { /* quota exceeded or private browsing */ }
}

function _loadSettings(): PersistedModeSettings | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    // v1+: savedLoraPerMode is lora_id-keyed; use the embedded snapshot to
    // translate back to filenames immediately. Reconciliation against the
    // fresh map happens in loadModels() once /installed returns.
    if (parsed && parsed._version === _PERSIST_VERSION && parsed._loraFilenameSnapshot) {
      const snapshot: Record<string, string> = parsed._loraFilenameSnapshot
      const translated: Partial<Record<GenerationMode, LoraModeBlob>> = {}
      for (const [mode, m] of Object.entries(parsed.savedLoraPerMode || {})) {
        if (m) translated[mode as GenerationMode] = _modeBlobToFilenameKeyed(m as LoraModeBlob, snapshot)
      }
      return {
        generationMode: parsed.generationMode,
        selectedModelPerMode: parsed.selectedModelPerMode || {},
        // Strip ephemeral file-bearing fields at load too — protects existing
        // users whose localStorage was written by a pre-fix version and still
        // contains stale image_start / image_refs / etc. paths. New saves will
        // be already-clean from _saveSettings; this is the migration safety
        // net so the first post-update page load can't immediately rehydrate
        // ghost references.
        savedParamsPerMode: _stripEphemeralParams(parsed.savedParamsPerMode || {}),
        savedLoraPerMode: translated,
        savedPromptPerMode: parsed.savedPromptPerMode || {},
        studioVideoWorkflow: parsed.studioVideoWorkflow,
        studioImageWorkflow: parsed.studioImageWorkflow,
        audioSubMode: parsed.audioSubMode,
        selectedModelPerAudioSubMode: parsed.selectedModelPerAudioSubMode || {},
        inferenceStepsPerModel: _normalizeRememberedSteps(parsed.inferenceStepsPerModel),
        kreaIdentitySettingsPerModel: _normalizeRememberedKreaSettings(parsed.kreaIdentitySettingsPerModel),
        enhanceOnGenerationDefault: parsed.enhanceOnGenerationDefault === true,
        h3OptimizationPreferences: parsed.h3OptimizationPreferences || {},
        _loraFilenameSnapshot: snapshot,
      }
    }
    // Legacy (no version): blob is already filename-keyed, return as-is —
    // but still strip ephemeral fields out for the same migration-safety reason.
    const legacy = parsed as PersistedModeSettings
    return {
      ...legacy,
      savedParamsPerMode: _stripEphemeralParams(legacy.savedParamsPerMode || {}),
    }
  } catch { return null }
}

/** Fetch a model's defaults from the backend and merge primary fields
 *  into params. Shared between `selectModel` (explicit model pick) and
 *  `setGenerationMode` (mode switch where the per-mode active model
 *  may change). Without this, switching from LTX-2 (8 steps) to Flux 2
 *  Klein 9B (4 steps) or HiDream Dev (28 steps) would silently keep
 *  the slider at the previous model's value.
 *
 *  Only overrides "primary" model-tuned numeric fields. Leaves
 *  user-intent fields (prompt, seed, negative_prompt, resolution,
 *  repeat_generation, activated_loras) alone — those should survive
 *  model switches.
 *
 *  Race-safe: applies only if the same model is still active when
 *  the fetchDefaults promise resolves. Guards against rapid model
 *  switching from leaving a stale model's defaults applied.
 */
// String list — some of these (sample_solver, embedded_guidance_scale,
// audio_guidance_scale) aren't declared on GenerateParams but the
// params object is loose enough to carry them through to the backend.
const _PRIMARY_MODEL_DEFAULT_FIELDS: ReadonlyArray<string> = [
  'num_inference_steps',
  'guidance_scale',
  'guidance_phases',
  'guidance2_scale',
  'switch_threshold',
  'flow_shift',
  'sample_solver',
  'embedded_guidance_scale',
  'audio_guidance_scale',
  // Perturbation config for the STG slider. These are inert unless
  // perturbation_switch === 2, which startGeneration derives from the
  // STG slider — the server-side fallback layers ([9]) are wrong for
  // LTX-2 22B (needs [28] from the model's settings file), so the
  // model-correct values must ride along with the request.
  // Deliberately NOT copied: perturbation_switch and stg_scale — older
  // generated settings files carry perturbation_switch: 2 / stg_scale: 1.0
  // from the settings-file era, and copying them would silently re-enable
  // STG on every generation.
  'perturbation_layers',
  'perturbation_start_perc',
  'perturbation_end_perc',
  // Default state of the Reference Pipeline toggle (10Eros defs set it to
  // true). Only copied when the model's settings carry the key, so models
  // without it keep whatever the user last chose — and startGeneration
  // strips it for models that lack the capability anyway. Unchecking the
  // toggle holds until the model is re-selected, same as steps/guidance.
  'reference_pipeline',
  // LM sampling knobs for the ACE-Step 1.5 family (and other LM-staged
  // audio models). Their handlers seed tuned values (temperature 0.85,
  // top_p 0.9, top_k off, LM CFG 2.5); without hydration the UI showed
  // and SENT its generic temperature 1.0. Only models whose defaults
  // carry these keys are affected — video model settings don't include
  // them, so nothing changes there.
  'temperature',
  'top_p',
  'top_k',
  'alt_guidance_scale',
  // Sliding-window geometry. The UI only writes sliding_window_size when
  // the user touches the Advanced slider, so without hydration a request
  // carries NO window size and the backend inherits one from unrelated
  // primary settings — SCAIL-2 (window default 81) then ran a 10s
  // generation as a single 160-frame window and overflowed VRAM at
  // resolutions that fit fine per-window. LTX-2's defaults carry 481
  // (~19s), so typical LTX generations stay single-window as before.
  'sliding_window_size',
  'sliding_window_overlap',
  // Native video-to-video editing defaults. These are model-owned controls,
  // while the uploaded source and mask paths remain ephemeral.
  'denoising_strength',
  'masking_strength',
  // Control-video coupling for the SCAIL-2 / Wan-Animate class:
  // force_fps "control" makes the output follow the guide video's frame
  // rate (user-reported: 25fps source came out 16fps without it), and
  // audio_prompt_type "R" remuxes the guide's audio track into the
  // output (user-reported: outputs were silent). Only the scail2 model
  // settings carry force_fps; every other model's audio_prompt_type
  // defaults to "" which matches the UI default, so nothing changes
  // elsewhere.
  'force_fps',
  'audio_prompt_type',
]

// Monotonic sequence for loadModelOptions staleness detection — only the
// most recently requested model's options may touch the store.
let _modelOptionsSeq = 0
let _loraLoadSeq = 0
let _titleGenerationContextEpoch = 0
let _titleGenerationContextActive = false
let _modelsLoadInFlight: Promise<void> | null = null
let _modelCatalogReadFailed = false
let _startupDefaultsPending: { modelType: string; baseline: GenerateParams } | null = null
let _startupOptionsPending: { modelType: string; baseline: GenerateParams } | null = null

function _catalogModels(models: api.ApiModel[]): ModelDef[] {
  const variants = models.flatMap(model => model.krea_identity_variants ?? [])
  indexKreaVariants(variants)
  const native = variants.flatMap(variant => {
    const source = models.find(model => model.model_type === variant.source_model_type)
    const template = models.find(model => model.model_type === variant.edit_architecture)
    if (!source || !template) return []
    return [{ ...template, model_type: variant.variant_id, name: source.name, nsfw_only: source.nsfw_only }]
  })
  return [...[...models, ...native].map(model => ({
    ...model,
    guidance_max_phases: model.guidance_max_phases ?? 1,
    fps: model.fps ?? 16,
    is_downloaded: model.is_downloaded ?? false,
    nsfw_only: model.nsfw_only ?? false,
  })), ...SFX_VIRTUAL_MODELS]
}

async function _readModelCatalog() {
  try {
    const data = await api.fetchModels()
    _modelCatalogReadFailed = false
    return data
  } catch (error) {
    _modelCatalogReadFailed = true
    throw error
  }
}

async function _coalesceModelLoad(load: () => Promise<void>, freshCatalog = false): Promise<void> {
  if (_modelsLoadInFlight) {
    await _modelsLoadInFlight
    if (!freshCatalog) return
  }
  const pending = load()
  _modelsLoadInFlight = pending
  try { await pending }
  finally { if (_modelsLoadInFlight === pending) _modelsLoadInFlight = null }
}

function _normalizeRememberedSteps(values: unknown): Record<string, number> {
  if (!values || typeof values !== 'object' || Array.isArray(values)) return {}
  return Object.fromEntries(Object.entries(values).filter(([model, count]) => (
    model.trim().length > 0 && model.length <= 200
    && typeof count === 'number' && Number.isInteger(count) && count >= 1 && count <= 1000
  )).slice(0, 1000))
}

function _normalizeRememberedKreaSettings(values: unknown): Record<string, KreaIdentitySettings> {
  if (!values || typeof values !== 'object' || Array.isArray(values)) return {}
  return Object.fromEntries(Object.entries(values)
    .filter(([model, settings]) => isKreaIdentityEdit(model)
      && settings && typeof settings === 'object' && !Array.isArray(settings))
    .map(([model, settings]) => [model, normalizeKreaIdentitySettings(settings)]))
}

function _kreaCustomSettingsForModel(
  existing: GenerateParams['custom_settings'],
  modelType: string,
  remembered: Record<string, KreaIdentitySettings>,
): GenerateParams['custom_settings'] {
  const settings = { ...existing }
  delete settings.ref_position
  delete settings.ref_position_a
  delete settings.krea2_ref_boost
  delete settings.krea2_ref_boost_a
  delete settings.krea2_grounding_px
  if (isKreaIdentityEdit(modelType)) {
    Object.assign(settings, normalizeKreaIdentitySettings(remembered[modelType], hasKreaPlacement(modelType)))
  }
  return Object.keys(settings).length ? settings : undefined
}

function _rememberedModelSteps(
  state: Pick<AppState, 'inferenceStepsPerModel'>,
  modelType: string,
  options?: ModelOptions | null,
): number | undefined {
  const remembered = state.inferenceStepsPerModel[modelType]
  if (remembered == null || options?.lock_inference_steps) return undefined
  if (!options) return remembered
  const min = Math.max(1, options.inference_steps_min ?? 1)
  const max = Math.max(min, options.inference_steps_max ?? 50)
  return Math.max(min, Math.min(max, remembered))
}

function _applyModelDefaults(
  storeGet: () => Pick<AppState, 'selectedModelPerMode' | 'generationMode' | 'params' | 'inferenceStepsPerModel' | 'kreaIdentitySettingsPerModel' | 'modelOptions' | 'modelsLoading' | 'modelsLoadError'>,
  storeSet: (fn: (s: { params: GenerateParams }) => { params: GenerateParams }) => void,
  modelType: string,
  preserveEditsSince?: GenerateParams,
): Promise<boolean> {
  const before = storeGet()
  const contextEpoch = _titleGenerationContextEpoch
  const pending = before.modelsLoading || before.modelsLoadError || preserveEditsSince
    ? {modelType, baseline: preserveEditsSince || before.params} : null
  // A model can be changed while a startup error is visible. Track its
  // failed defaults too, rather than retaining the previous model's retry.
  if (pending) _startupDefaultsPending = pending
  return api.fetchDefaults(modelType).then((d) => {
    if (!d || typeof d !== 'object') return false
    // Race guard: model may have been switched again while this fetch
    // was in flight. Apply only if still the active model in current mode.
    const state = storeGet()
    if (contextEpoch !== _titleGenerationContextEpoch) return true
    const active = state.selectedModelPerMode[state.generationMode]
    if (active !== modelType) return true
    const overrides: Record<string, unknown> = {}
    for (const field of _PRIMARY_MODEL_DEFAULT_FIELDS) {
      if (preserveEditsSince && !Object.is(
        (state.params as unknown as Record<string, unknown>)[field],
        (preserveEditsSince as unknown as Record<string, unknown>)[field],
      )) continue
      if (
        ['guidance_phases', 'guidance2_scale', 'switch_threshold'].includes(field)
        && state.modelOptions?.model_type === modelType
        && (state.params as unknown as Record<string, unknown>)[field] != null
      ) continue
      // A one-click Full -> Pruned Turbo recommendation switches models and
      // then restores the managed low-step preset. Do not let the asynchronous
      // base-model defaults response race in afterward and put it back at
      // 20 steps. loadModelOptions applies the same Turbo contract.
      if (
        field === 'num_inference_steps'
        && modelType.startsWith('minimax_h3')
        && state.params.minimax_h3_turbo_mode === true
      ) {
        continue
      }
      if (field === 'num_inference_steps') {
        const remembered = _rememberedModelSteps(state, modelType,
          state.modelOptions?.model_type === modelType ? state.modelOptions : undefined)
        if (remembered != null) {
          overrides.num_inference_steps = remembered
          continue
        }
        const turbo = state.modelOptions?.model_type === modelType
          ? state.modelOptions.minimax_h3_turbo : null
        if (state.params.minimax_h3_turbo_mode === false && turbo?.default_enabled
          && turbo.unaccelerated_steps != null) {
          overrides.num_inference_steps = turbo.unaccelerated_steps
          continue
        }
      }
      if ((d as Record<string, unknown>)[field] !== undefined) {
        overrides[field] = (d as Record<string, unknown>)[field]
      }
    }
    // model_mode has model-specific types: number for some music and image
    // models, string for speech languages and speakers. Reset it with the
    // selected model's defaults unless the user changed it during this fetch.
    if (!preserveEditsSince || Object.is(state.params.model_mode, preserveEditsSince.model_mode)) {
      overrides.model_mode = d.model_mode ?? undefined
    }
    if (!preserveEditsSince || state.params.custom_settings === preserveEditsSince.custom_settings) {
      overrides.custom_settings = _kreaCustomSettingsForModel(state.params.custom_settings, modelType, state.kreaIdentitySettingsPerModel)
    }
    // Fish's saved duration is an optional maximum, with zero selecting Auto.
    // Hydrate it alongside the visible seconds so saved positive limits survive
    // startup. Never inherit another speech model's duration or overwrite a
    // limit edited while this defaults request was in flight.
    let fishDuration: number | undefined
    if ((modelType === 'fish_drama3' || modelType === 'fish_drama3_int4' || modelType === 'fish_drama3_small')
      && typeof d.duration_seconds === 'number' && Number.isFinite(d.duration_seconds)
      && d.duration_seconds >= 0
      && Object.is(state.params.duration_seconds, (preserveEditsSince ?? before.params).duration_seconds)) {
      overrides.duration_seconds = d.duration_seconds
      const options = state.modelOptions?.model_type === modelType ? state.modelOptions : null
      if (d.duration_seconds > 0 || options) {
        fishDuration = d.duration_seconds === 0 && options?.speech_auto_duration
          ? 0 : Math.max(1, Math.min(options?.duration_slider?.max ?? 300,
            d.duration_seconds || options?.duration_slider?.default || 60))
      }
    }
    if (Object.keys(overrides).length > 0) {
      storeSet(s => ({ params: { ...s.params, ...overrides } as GenerateParams,
        ...(fishDuration != null ? {durationSeconds: fishDuration} : {}),
      }))
    }
    return true
  }).then(loaded => {
    if (loaded && pending && _startupDefaultsPending === pending) _startupDefaultsPending = null
    return loaded
  }).catch(() => false) // A failed defaults read must not break a model switch.
}

async function _loadStartupOptions(get: () => AppState, modelType: string, recover = false) {
  const pending = recover && _startupOptionsPending?.modelType === modelType
    ? _startupOptionsPending : {modelType, baseline: get().params}
  _startupOptionsPending = pending
  await get().loadModelOptions(modelType, recover ? pending.baseline : undefined)
  if (get().modelOptions?.model_type === modelType && _startupOptionsPending === pending) _startupOptionsPending = null
}

// Family → generation mode mapping
const familyModeMap: Record<string, GenerationMode> = {
  flux: 'image',
  flux2: 'image',
  flux3: 'image',
  moss_image: 'image',
  ming_image: 'image',
  sensenova: 'image',
  ideogram4: 'image',
  ideogram46: 'image',
  minimax_h3_image: 'image',
  fibo2: 'image',
  qwen: 'image',
  z_image: 'image',
  krea2: 'image',
  hidream: 'image',
  wan: 'video',
  wan2_2: 'video',
  hunyuan: 'video',
  hunyuan_1_5: 'video',
  ltxv: 'video',
  ltx2: 'video',
  kandinsky5: 'video',
  tts: 'audio',
  // LongCat Video and image-and-voice Avatar are both Studio Video generators.
  // Their user-facing workflows are distinct from the legacy editing engine.
  longcat: 'video',
}

export const ALIGNED_REMAKE_SWAP_MODEL = 'viggle_remake_swap_aligned'

export function remakeEditSubMode(modelType?: string): 'recast' | 'edit_anything' | null {
  if (modelType === 'viggle_remake_edit') return 'edit_anything'
  if (modelType === 'viggle_remake_swap' || modelType === ALIGNED_REMAKE_SWAP_MODEL) return 'recast'
  return null
}

export function studioRemakeInputError(state: Pick<AppState, 'params' | 'generationMode' | 'editSubMode' | 'editVideoPath' | 'editVideoDuration'>): string | null {
  const {params} = state
  const requiredMode = remakeEditSubMode(params.model_type)
  if (!requiredMode) return null
  if (state.generationMode !== 'avatar' || state.editSubMode !== requiredMode) {
    return requiredMode === 'recast'
      ? 'Choose Replace People for the selected Remake model.'
      : 'Choose Edit Scene → Prompt Edit for the selected Remake model.'
  }
  const aligned = params.model_type === ALIGNED_REMAKE_SWAP_MODEL
  if (!aligned && !String(params.prompt || '').trim()) return 'Describe the changes you want in the edited clip.'
  if (!state.editVideoPath || !params.video_guide) return 'Add a source video for the Remake edit.'
  const paths = Array.isArray(params.image_refs) ? params.image_refs.filter(Boolean) : []
  if (aligned && paths.length !== 1) return 'Choose one replacement character image.'
  if (!aligned && (paths.length < 1 || paths.length > 4)) return 'Add 1–4 edited reference frames.'
  if (!Number.isFinite(state.editVideoDuration) || state.editVideoDuration <= 0) {
    return 'Wait for the source video duration to load.'
  }
  if (state.editVideoDuration < 3.75) return 'Choose a source video at least 3.75 seconds long.'
  const start = Number(params.viggle_trim_start ?? 0)
  const end = Number(params.viggle_trim_end ?? (345 / 24))
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0
    || end - start < 3.75 || end > Math.min(state.editVideoDuration, 345 / 24) + 0.000001) {
    return 'Choose a valid source range.'
  }
  if (!aligned) {
    const times = Array.isArray(params.viggle_remake_frame_times) ? params.viggle_remake_frame_times : []
    if (times.length !== paths.length
      || times.some(time => !Number.isFinite(Number(time)) || Number(time) < start || Number(time) > end)) {
      return 'Keep every frame timestamp inside the selected source range.'
    }
  }
  return null
}

// Model types classified as Avatar even though their family is primarily Video
const avatarModelTypes = new Set([
  'multitalk',
  'multitalk_720p',
  'fantasy',
  'infinitetalk',
  'infinitetalk_multi',
  'steadydancer',
  'i2v_2_2_multitalk',
  'animate',
  'hunyuan_avatar',
  'viggle_remake_swap',
  'viggle_remake_edit',
  ALIGNED_REMAKE_SWAP_MODEL,
])

// Model types classified as Video Edit (Kiwi Edit, Chrono Edit)
const videoEditModelTypes = new Set([
  'kiwi_edit',
  'kiwi_edit_instruct_only',
  'kiwi_edit_reference_only',
  'chrono_edit',
  'chrono_edit_distill',
  'lucy_edit_fastwan',
  'lucy_edit_fastwan_1_1',
  // Dedicated to Edit → Recast; the general SCAIL Fast profile remains in
  // Studio Video/Animate.
  'scail2_14B_recast_fast',
  // Remake models belong only to their matching Edit Clip task.
  'viggle_remake_swap',
  'viggle_remake_edit',
  ALIGNED_REMAKE_SWAP_MODEL,
  // Regenerate 2K IC is invoked from Tools, never as a normal video model.
  'minimax_h3_regenerate_ic',
])

// Audio sub-families: split the single "tts" family into Speech, Music, SFX
const audioSubFamilies: ModelFamily[] = [
  { id: 'tts_speech', label: 'Text to Speech', order: 200 },
  { id: 'tts_music', label: 'Music', order: 201 },
  { id: 'tts_sfx', label: 'Sound Effects', order: 202 },
]

// Model types that belong to the Music sub-family (everything else in
// tts → Speech). Membership is prefix-based for the known music model
// lines so newly added variants (e.g. new ACE-Step checkpoints)
// classify correctly without touching this file — the XL SFT models
// were invisible in the Music group because an id list here missed
// them. Keep the explicit set for one-off ids that don't share a
// prefix with their line.
const musicModelTypes = new Set<string>([])
const musicModelPrefixes = ['ace_step', 'ace_music_v1_flash', 'heartmula', 'minimax_music3', 'yue2']

function isMusicModelType(modelType: string): boolean {
  if (musicModelTypes.has(modelType)) return true
  return musicModelPrefixes.some(p => modelType.startsWith(p))
}

// Model types that belong to the SFX sub-family (MMAudio variants)
const sfxModelTypes = new Set([
  'mmaudio_v2',
  'mmaudio_nsfw',
])

// Virtual MMAudio model entries (injected into model list alongside backend models)
const SFX_VIRTUAL_MODELS: ModelDef[] = [
  { model_type: 'mmaudio_v2', name: 'MMAudio v2', family: 'tts', architecture: 'mmaudio', is_i2v: false, is_t2v: false, guidance_max_phases: 1, fps: 0, is_downloaded: true },
  { model_type: 'mmaudio_nsfw', name: 'MMAudio NSFW', family: 'tts', architecture: 'mmaudio', is_i2v: false, is_t2v: false, guidance_max_phases: 1, fps: 0, is_downloaded: false, nsfw_only: true },
]

// Default enabled models (shown by default in selectors)
const DEFAULT_ENABLED_MODELS = new Set([
  // Image
  // Keep the general-purpose Flux default plus the complete Krea 2 family:
  // base RAW/Turbo generation and their identity-preserving Edit variants.
  // Other image models remain opt-in through Model Visibility.
  'flux2_klein_9b',
  'flux3_klein',
  'h3_image',
  'ideogram46_dev_fp8',
  'ideogram46_dev_int8',
  'moss_image_sft',
  'moss_image_edit',
  'moss_image_edit_hq',
  'fibo2_dev',
  'fibo2_edit_turbo',
  'qwen_image_21_7B',
  'qwen_image_21_7B_turbo',
  'krea2_raw',
  'krea2_turbo',
  'krea2_raw_edit',
  'krea2_turbo_edit',
  // Video
  // LTX-2.3 remains available for Retake, Prompt Edit and Outpaint.
  // Frames, References, Avatar, Extend and Blend use the narrower
  // workflow defaults defined in modelVisibility.ts.
  'ltx2_22B_distilled_1_1',
  // LTX-2.5's official split Distilled workflow. The large gated component
  // pack downloads only when selected for the first time.
  'ltx2_25',
  // SCAIL-2 character animation (Animate a character with a control
  // video). Fast = lightx2v distill bundled (6 steps, no CFG, ~13x).
  'scail2_14B',
  'scail2_14B_fast',
  'scail2_14B_recast_fast',
  // MiniMax H3 Base: text, first/last-frame video, and native stereo audio.
  'minimax_h3',
  'minimax_h3_full',
  'minimax_h3_voice_audio',
  'viggle_animate',
  // H3 Remake checkpoints are available only through their matching Edit Clip task.
  'viggle_remake_swap',
  'viggle_remake_edit',
  // Fused four-step H3 and dedicated LongCat Avatar workflows.
  'minimax_h3_fused_turbo',
  'longcat_avatar',
  'longcat_avatar_multi',
  // MiniMax H3 Ref2VA: ordered image, video, and audio references.
  'minimax_h3_ref2va',
  'minimax_h3_ref2va_fused_turbo',
  // Audio — Speech
  'kugelaudio_0_open',
  'qwen3_tts_base',
  'qwen3_tts_customvoice',
  'qwen3_tts_voicedesign',
  // Audio — Music
  'ace_step_v1_5_turbo_lm_4b',
  'ace_step_v1_5_xl',
  'ace_step_v1_5_xl_turbo_lm_4b',
  'ace_step_v1_5_xl_sft',
  'ace_step_v1_5_xl_sft_lm_4b',
  'minimax_music3',
  'ace_music_v1_flash',
  'yue2',
  // Audio — SFX
  'mmaudio_v2',
])

/* Version of the curated defaults list above. enabledModels is a stored
 * whitelist, so existing installs never re-read DEFAULT_ENABLED_MODELS —
 * without this, entries added to the curated list in an update stay
 * invisible for everyone who ever opened the app before. Bump the
 * version when adding entries and list them under that version below:
 * they get merged into existing installs' whitelists exactly ONCE, so
 * a user who then disables them stays disabled forever. (This is
 * deliberately narrower than auto-enabling every unknown model — only
 * the curated list's own additions are pushed.) */
const DEFAULTS_VERSION = 31
const DEFAULTS_ADDED_IN: Record<number, string[]> = {
  // v1.2.0: the ACE-Step XL SFT pair; LM_4B becomes the music default.
  2: ['ace_step_v1_5_xl_sft', 'ace_step_v1_5_xl_sft_lm_4b'],
  // v1.3.0: SCAIL-2 character animation, base + lightx2v-distilled Fast.
  3: ['scail2_14B', 'scail2_14B_fast'],
  // Dedicated Recast recipe: native replacement + official I2V LightX point.
  4: ['scail2_14B_recast_fast'],
  // Krea 2 image generation + identity-preserving image editing.
  5: ['krea2_raw', 'krea2_turbo', 'krea2_raw_edit', 'krea2_turbo_edit'],
  // MiniMax H3 Base native audio-video generation.
  6: ['minimax_h3'],
  // MiniMax H3 Base Omni Reference (Ref2VA).
  7: ['minimax_h3_ref2va'],
  // Full 33B H3 variants alongside the recommended Pruned 20B entries.
  8: ['minimax_h3_full', 'minimax_h3_ref2va_full'],
  // LTX-2.5 official Distilled T2V/I2V with synchronized native audio.
  9: ['ltx2_25'],
  // MiniMax-Music3 long-form stereo song generation.
  10: ['minimax_music3'],
  // Experimental MATLOWAI fused four-step H3 Frames + References variants.
  11: ['minimax_h3_fused_turbo', 'minimax_h3_ref2va_fused_turbo'],
  12: ['minimax_h3_vdn', 'minimax_h3_vdn_full', 'minimax_h3_voice_audio'],
  13: ['viggle_animate'],
  14: ['yue2'],
  15: ['yue2'], // v2.2 music default; enable once, then preserve user changes.
  16: ['qwen_image_21_7B'],
  17: ['minimax_h3_ref2va_singularity'],
  // MiniMax H3 Singularity Frames companion; preserve existing visibility choices.
  18: ['minimax_h3_singularity'],
  // Reserved: DaSiWa checkpoints are user imports, without curated additions.
  // Keep the version so earlier local visibility preferences remain valid.
  19: [],
  // Scoped defaults apply to fresh installs and explicit resets. Do not
  // replace existing installations' saved visibility choices on update.
  20: [],
  // Official eight-step Qwen checkpoint; expose once without selecting it.
  21: ['qwen_image_21_7B_turbo'],
  // Native FLUX 3 image generation/editing; retain the user's selected model.
  22: ['flux3_klein'],
  // Curated-data MOSS Image; Base remains available in Model Visibility.
  23: ['moss_image_sft'],
  // MOSS Image's dedicated ordered-reference editing checkpoints.
  24: ['moss_image_edit', 'moss_image_edit_hq'],
  // Fibo Dev and its separate four-step reference/masked editor.
  25: ['fibo2_dev', 'fibo2_edit_turbo'],
  // Pika H3 Flex gets workflow defaults through scoped visibility only.
  26: [],
  // H3 Remake checkpoints: Replace People and Edit Scene.
  27: ['viggle_remake_swap', 'viggle_remake_edit'],
  28: ['h3_image'],
  29: ['ideogram46_dev_fp8'],
  30: ['ideogram46_dev_int8'],
  31: ['ace_music_v1_flash'],
}
const SCOPED_DEFAULTS_ADDED_IN: Record<number, Partial<Record<ModelVisibilityScope, readonly string[]>>> = {
  26: {
    'video:frames': ['minimax_h3_pika_flex'],
    'video:references': ['minimax_h3_ref2va_pika_flex'],
  },
}
const DEFAULTS_VERSION_KEY = 'maestro_defaults_version'

export const DEFAULT_DIRECTOR_VIDEO_MODEL = 'minimax_h3_ref2va_fused_turbo'
const DEFAULT_MUSIC_MODEL = 'yue2'
// Separate from model visibility: enabling a model and selecting a default
// are different preferences. Persist the migration so later choices survive
// restarts and changes to Pinokio's browser origin.
const MUSIC_DEFAULTS_VERSION = 1
const MUSIC_DEFAULTS_KEY = 'maestro_music_defaults_version'
let _musicDefaultsVersion = 0

const ENABLED_MODELS_KEY = 'maestro_enabled_models'
const MODEL_VISIBILITY_OVERRIDES_KEY = 'maestro_model_visibility_overrides_v1'
function _loadModelVisibilityOverrides(): ModelVisibilityOverrides {
  try { return normalizeModelVisibilityOverrides(JSON.parse(localStorage.getItem(MODEL_VISIBILITY_OVERRIDES_KEY) || '{}')) }
  catch { return {} }
}
let _modelVisibilityOverrides = _loadEnabledModels()
  ? _loadModelVisibilityOverrides()
  : defaultVisibilityOverrides(DEFAULT_ENABLED_MODELS, DEFAULT_ENABLED_MODELS)
let _initializedMatureModels = new Set<string>()
let _modelVisibilityHydrated = false
let _modelVisibilityDefaultsVersion = 1
let _modelVisibilitySaveTask: Promise<void> = Promise.resolve()

function _saveEnabledModels(models: Set<string>, overrides = _modelVisibilityOverrides) {
  _modelVisibilityOverrides = overrides
  try {
    localStorage.setItem(ENABLED_MODELS_KEY, JSON.stringify([...models]))
    localStorage.setItem(MODEL_VISIBILITY_OVERRIDES_KEY, JSON.stringify(overrides))
  } catch { /* quota exceeded */ }
  const payload = {
    enabled_models: [...models],
    mode_overrides: overrides,
    initialized_mature_models: [..._initializedMatureModels],
    defaults_version: _modelVisibilityDefaultsVersion,
  }
  _modelVisibilitySaveTask = _modelVisibilitySaveTask
    .catch(() => { /* a later save should still run */ })
    .then(async () => {
      try {
        await api.updateModelVisibility(payload)
      } catch (error) {
        console.warn('Failed to persist model visibility:', error)
      }
    })
}

function _loadEnabledModels(): Set<string> | null {
  try {
    const raw = localStorage.getItem(ENABLED_MODELS_KEY)
    if (raw) return new Set(JSON.parse(raw))
  } catch { /* ignore */ }
  return null
}

function _markMatureModelsInitialized(
  models: ModelDef[],
  modelTypes?: Iterable<string>,
) {
  const requested = modelTypes ? new Set(modelTypes) : null
  for (const model of models) {
    if (
      model.nsfw_only
      && (requested == null || requested.has(model.model_type))
    ) {
      _initializedMatureModels.add(model.model_type)
    }
  }
}

function _enableUninitializedMatureModels(
  models: ModelDef[],
  enabledModels: Set<string>,
): Set<string> | null {
  const next = new Set(enabledModels)
  let changed = false
  for (const model of models) {
    if (
      model.nsfw_only
      && !_initializedMatureModels.has(model.model_type)
    ) {
      _initializedMatureModels.add(model.model_type)
      next.add(model.model_type)
      changed = true
    }
  }
  return changed ? next : null
}

// Default model_type per generation mode
const modeDefaultModel: Record<GenerationMode, string> = {
  image: 'flux2_klein_9b',
  video: 'ltx2_25',
  audio: 'kugelaudio_0_open',
  // Edit initially opens in Retake, whose curated compatible model is LTX-2.3.
  // An empty preference fell back to the first legacy LTX family entry even
  // though that checkpoint was not enabled in the selector.
  avatar: 'ltx2_22B_distilled_1_1',
  tools: '',   // Tools is non-generative post-processing — owns no model
}

export function getFamilyMode(familyId: string): GenerationMode {
  return familyModeMap[familyId] || 'video'
}

/** Get the effective generation mode for a specific model (respects per-model overrides) */
export function getModelMode(modelType: string, familyId: string): GenerationMode {
  if (avatarModelTypes.has(modelType)) return 'avatar'
  return getFamilyMode(familyId)
}

/** Director models whose image/audio conditioning strengths are fixed at 1.0. */
export function directorModelUsesFixedMediaStrength(
  modelType: string | undefined,
  architecture?: string | null,
): boolean {
  return [modelType, architecture].some(value => {
    const normalized = String(value || '').toLowerCase()
    return normalized.startsWith('minimax_h3') || normalized.startsWith('ltx2_25')
  })
}

export function getFamiliesForMode(mode: GenerationMode, allFamilies: ModelFamily[], editSubMode?: string, audioSubMode?: string): ModelFamily[] {
  if (mode === 'avatar') {
    // Recast includes the H3 Remake Replace People recipe; SCAIL-2 Recast and
    // Repaint remain under Wan. Other scene edits use LTX plus H3 Remake Edit.
    if (editSubMode === 'recast') {
      return allFamilies.filter(f => f.id === 'wan' || f.id === 'minimax_h3')
    }
    if (editSubMode === 'restyle') {
      return allFamilies.filter(f => f.id === 'wan')
    }
    if (editSubMode === 'edit_anything') {
      return allFamilies.filter(f => ['ltx2', 'ltxv', 'minimax_h3'].includes(f.id))
    }
    if (editSubMode === 'outpaint') return allFamilies.filter(f => ['ltx2', 'ltxv', 'minimax_h3'].includes(f.id))
    return allFamilies.filter(f => f.id === 'ltx2' || f.id === 'ltxv')
  }
  if (mode === 'audio') {
    // Filter to the active audio sub-mode family
    if (audioSubMode === 'speech') return audioSubFamilies.filter(f => f.id === 'tts_speech')
    if (audioSubMode === 'music') return audioSubFamilies.filter(f => f.id === 'tts_music')
    if (audioSubMode === 'sfx') return audioSubFamilies.filter(f => f.id === 'tts_sfx')
    if (audioSubMode === 'mixer' || audioSubMode === 'revoice') return []
    return audioSubFamilies
  }
  return allFamilies.filter(f => getFamilyMode(f.id) === mode)
}

/** Get models for a family ID, optionally filtered by generation mode */
export function getModelsForFamily(familyId: string, allModels: ModelDef[], mode?: GenerationMode, editSubMode?: string): ModelDef[] {
  if (familyId === 'tts_speech') {
    return allModels.filter(m => !m.world_model && m.family === 'tts' && !isMusicModelType(m.model_type) && !sfxModelTypes.has(m.model_type))
  }
  if (familyId === 'tts_music') {
    return allModels.filter(m => !m.world_model && m.family === 'tts' && isMusicModelType(m.model_type))
  }
  if (familyId === 'tts_sfx') {
    return allModels.filter(m => !m.world_model && m.family === 'tts' && sfxModelTypes.has(m.model_type))
  }
  const familyModels = allModels.filter(m => !isNativeKreaEdit(m.model_type) && !m.world_model && m.family === familyId)
  if (mode === 'avatar' && editSubMode === 'outpaint' && familyId === 'minimax_h3') {
    return familyModels.filter(m => ['minimax_h3', 'minimax_h3_full'].includes(m.model_type))
  }
  // When mode is specified and the family spans multiple modes, filter to matching models
  if (mode === 'avatar') {
    // Recast exposes its dedicated native-replacement Fast recipe plus HQ.
    if (editSubMode === 'recast') {
      if (familyId === 'minimax_h3') {
        return familyModels.filter(m => remakeEditSubMode(m.model_type) === 'recast')
      }
      return familyModels.filter(m =>
        m.model_type === 'scail2_14B_recast_fast'
        || m.model_type === 'scail2_14B'
      )
    }
    // Prompt Edit includes the H3 Remake scene-edit recipe alongside LTX.
    if (editSubMode === 'edit_anything' && familyId === 'minimax_h3') {
      return familyModels.filter(m => m.model_type === 'viggle_remake_edit')
    }
    // Repaint intentionally mirrors Studio Video/Frames SCAIL Animate:
    // the edited first frame is the primary image and the source video
    // supplies motion/camera movement.
    if (editSubMode === 'restyle') {
      return familyModels.filter(m =>
        m.model_type === 'scail2_14B_fast'
        || m.model_type === 'scail2_14B'
      )
    }
    return familyModels.filter(m => !avatarModelTypes.has(m.model_type) && !videoEditModelTypes.has(m.model_type))
  }
  if (mode === 'video') {
    // For video mode: exclude models that are classified as avatar or video edit
    return familyModels.filter(m => !avatarModelTypes.has(m.model_type) && !videoEditModelTypes.has(m.model_type))
  }
  return familyModels
}

/** Native image-suite capability filter shared by workflow/model selectors. */
export function modelSupportsImageWorkflow(
  model: ModelDef | undefined,
  workflow: StudioImageWorkflow,
  hasReferenceImages = false,
): boolean {
  if (!model || getModelMode(model.model_type, model.family) !== 'image') return false
  if (workflow === 'upscale') return true
  if (workflow === 'image_edit') return model.supports_image_edit_workspace === true
  if (workflow === 'inpaint') return model.supports_image_inpaint === true
  if (workflow === 'outpaint') return model.supports_image_outpaint === true
  // Generate is one adaptive surface. With no source images it presents both
  // T2I and I2I models; once an image is attached, only native edit/I2I
  // models remain eligible. An I2I-only model can therefore be selected
  // before adding its required source, and GenerateButton will request it.
  if (hasReferenceImages) return model.supports_image_edit === true
  return model.requires_image_reference !== true || model.supports_image_edit === true
}

function _normalizeStudioImageWorkflow(value: unknown): StudioImageWorkflow | null {
  if (value === 'new' || value === 'edit' || value === 'generate') return 'generate'
  if (value === 'image_edit' || value === 'inpaint' || value === 'outpaint' || value === 'upscale') return value
  return null
}

function _normalizeStudioVideoWorkflow(
  value: unknown,
  model?: ModelDef,
): StudioVideoWorkflow | null {
  // Titles is a UI-only Studio workflow. Keep it stable even if the selected
  // model is one of the specialized Avatar or Viggle engines.
  if (value === 'titles') return 'titles'
  // Older LongCat output recipes used Frames before the dedicated inputs existed.
  if (isLongCatAvatarModel(model)) return 'avatar'
  if (value === 'generate') return 'frames'
  if (value === 'animate' || model?.model_type === 'viggle_animate') return 'animate'
  if (
    value === 'frames'
    || value === 'avatar'
    || value === 'references'
    || value === 'extend'
    || value === 'blend'
    || value === 'retake'
    || value === 'prompt_edit'
    || value === 'outpaint'
    || value === 'repaint'
    || value === 'recast'
    || value === 'upscale'
    || value === 'film_grain'
  ) return value
  return _isOmniVideoModel(model) ? 'references' : null
}

/** Get the display family ID for a model (handles audio sub-families) */
export function getDisplayFamily(model: ModelDef): string {
  if (model.family === 'tts') {
    if (sfxModelTypes.has(model.model_type)) return 'tts_sfx'
    if (isMusicModelType(model.model_type)) return 'tts_music'
    return 'tts_speech'
  }
  return model.family
}

// Transient: the LTX model selected before entering either SCAIL-2 edit
// workflow, so leaving Recast/Repaint restores the user's prior edit model.
let _preScail2AvatarModel = ''
let _preViggleVideoModel = ''

const DEFAULT_RECAST_MAPPING: RecastCharacterMapping = {
  id: 'recast-a',
  target: 'person',
  refFile: null,
  refPath: '',
  refUrl: '',
  additionalRefs: [],
  referenceAlignedToSource: false,
}

function getDefaultModelForMode(
  mode: GenerationMode,
  families: ModelFamily[],
  models: ModelDef[],
  enabledModels?: ReadonlySet<string>,
): string {
  const isEnabled = (modelType: string) => !enabledModels || enabledModels.has(modelType)
  // Try the preferred default first
  const preferred = modeDefaultModel[mode]
  if (preferred && isEnabled(preferred) && models.some(m => m.model_type === preferred && !m.world_model)) {
    return preferred
  }
  // Fallback: first enabled model in the first family of this mode. Selecting
  // a disabled fallback leaves the trigger showing a model that is absent
  // from its own dropdown.
  const modeFamilies = getFamiliesForMode(mode, families)
  for (const family of modeFamilies) {
    const firstModel = getModelsForFamily(family.id, models, mode)
      .find(model => isEnabled(model.model_type))
    if (firstModel) return firstModel.model_type
  }
  return ''
}


export function enabledModelsForContext(
  state: Pick<AppState, 'enabledModels' | 'modelVisibilityOverrides' | 'generationMode' | 'studioVideoWorkflow' | 'studioImageWorkflow' | 'audioSubMode' | 'editSubMode'>,
  scope = getModelVisibilityScope(state),
): Set<string> {
  return enabledModelsInScope(state.enabledModels, state.modelVisibilityOverrides, scope)
}

export function getModelGroupsForVisibilityScope(
  scope: ModelVisibilityScope, families: ModelFamily[], models: ModelDef[],
): { family: ModelFamily; models: ModelDef[] }[] {
  const [media, workflow] = scope.split(':')
  const edits: Record<string, import('../types').EditSubMode> = {
    retake: 'retake', prompt_edit: 'edit_anything', outpaint: 'outpaint',
    repaint: 'restyle', recast: 'recast', inpaint: 'inpaint',
  }
  const edit = media === 'video' ? edits[workflow] : undefined
  const mode: GenerationMode = edit ? 'avatar' : media as GenerationMode
  return getFamiliesForMode(mode, families, edit, media === 'audio' ? workflow : undefined)
    .map(family => ({ family, models: getModelsForFamily(family.id, models, mode, edit).filter(model => {
      if (media === 'image') return modelSupportsImageWorkflow(model, workflow as StudioImageWorkflow)
      if (media !== 'video' || edit) return true
      if (workflow === 'animate') return model.model_type === 'viggle_animate'
      if (model.model_type === 'viggle_animate') return false
      if (['frames', 'references', 'avatar'].includes(workflow)) {
        return modelSupportsStudioVideoMediaIntent(model, {
          workflow: workflow as StudioVideoMediaIntent['workflow'], hasFrameGuidance: false,
          hasOmniReferences: false, hasAudioDrive: false,
        })
      }
      return !isLongCatAvatarModel(model)
    }) }))
    .filter(group => group.models.length > 0)
}

function reconcileModelVisibilitySelection(state: AppState) {
  if (state.generationMode === 'video' && ['frames', 'references', 'avatar'].includes(state.studioVideoWorkflow)) {
    state.reconcileStudioVideoCreateRoute('Enabled models changed')
    return
  }
  const scope = getModelVisibilityScope(state)
  const choices = getModelGroupsForVisibilityScope(scope, state.families, state.models)
    .flatMap(group => group.models).filter(model => isModelEnabledInScope(model.model_type, state.enabledModels, state.modelVisibilityOverrides, scope)
      && (!model.nsfw_only || state.servicesConfig?.nsfw_mode))
  if (!choices.some(model => model.model_type === kreaSource(state.params.model_type)) && choices[0]) state.selectModel(choices[0].model_type)
}

interface AppState {
  // Generation mode (top-level: image/video/audio/avatar)
  generationMode: GenerationMode
  setGenerationMode: (mode: GenerationMode) => void
  /** Last regular workflow selected inside the user-facing Studio Video tab. */
  studioVideoWorkflow: StudioVideoWorkflow
  /** Route a Studio workflow to its legacy video/avatar/tools engine. */
  setStudioVideoWorkflow: (workflow: StudioVideoWorkflow) => void
  /** Active video context saved while Titles uses the regular Advanced controls. */
  titleGenerationContext: TitleGenerationContext | null
  titleGenerationContextParamsHydrationKey: string | null
  enterTitleGenerationContext: (modelType?: string, params?: TitleGenerationParams) => void
  leaveTitleGenerationContext: () => void
  /** Compatibility field for saved state; Studio Generate is always automatic. */
  studioVideoCreateRoute: StudioVideoCreateRoute
  studioVideoEffectiveCreateRoute: StudioVideoEffectiveCreateRoute
  studioVideoModelPerCreateRoute: Partial<Record<StudioVideoEffectiveCreateRoute, string>>
  studioVideoRouteNotice: {
    message: string
    previousRoute: StudioVideoEffectiveCreateRoute
    previousModel: string
    undoable?: boolean
  } | null
  setStudioVideoCreateRoute: (route: StudioVideoCreateRoute) => void
  reconcileStudioVideoCreateRoute: (reason?: string) => void
  undoStudioVideoRoute: () => void
  clearStudioVideoRouteNotice: () => void
  /** Remember an explicit compatible model without changing media intent. */
  selectStudioVideoModel: (modelType: string) => void
  /** Last workflow selected inside Studio's Image tab. */
  studioImageWorkflow: StudioImageWorkflow
  /** Route an Image workflow to native generation or standalone upscale. */
  setStudioImageWorkflow: (workflow: StudioImageWorkflow) => void
  editSubMode: import('../types').EditSubMode
  setEditSubMode: (mode: import('../types').EditSubMode) => void
  // Edit mode state (persists across sub-mode switches)
  editVideoPath: string
  editVideoUrl: string
  editVideoFile: File | null
  editVideoDuration: number
  editVideoResolution: string  // "WxH" from source video
  editStartTime: number
  editEndTime: number
  editRetakeStrength: number
  /** CFG scale for prompt-driven edit modes. 1.0 = no CFG (the retake
   *  pipeline's legacy default — prompt barely influences the output).
   *  3.0-5.0 = strong prompt guidance (required for inpaint to actually
   *  replace content with prompt-specific pixels). */
  editPromptStrength: number
  /** LoRA strength for Edit Anything mode. 1.0 is the recommended start
   *  per the LoRA card; bump to 1.2 if the edit is too weak; lower below
   *  1.0 if the edit distorts unrelated content. */
  editAnythingLoraStrength: number
  /** Optional boundary-anchor images for Edit Anything. When set, the
   *  retake pipeline pins frame 0 / last frame of the edit range to these
   *  images instead of auto-extracting them from the source clip. Empty
   *  slots fall back to source frames — so if only the end anchor is set,
   *  the model morphs from source's actual start frame into the user's
   *  edited end frame across the range (the "Ironman suit forms over the
   *  man" effect). */
  editAnythingStartAnchor: string | null
  editAnythingEndAnchor: string | null
  /** SCAIL-2 Repaint edited first frame (uploaded or returned from Image mode). */
  editRepaintFrameFile: File | null
  editRepaintFramePath: string
  editRepaintFrameUrl: string
  /** Optional source-video → edited-frame semantic correspondences. */
  editRepaintMappings: RepaintRegionMapping[]
  /** Spatial quality profile shared with Recast's SCAIL-2 canvas logic. */
  editRepaintResolutionProfile: ScailResolutionProfile
  setEditRepaintFrame: (file: File | null, path: string, url: string) => void
  setEditRepaintMappings: (mappings: RepaintRegionMapping[]) => void
  /** Recast (SCAIL-2 Replace): who to swap out, as a SAM3 keyword. */
  editRecastTarget: string
  /** Number of matching people to track and replace (SCAIL-2 supports 1-5). */
  editRecastPersonCount: number
  /** Recast reference character image (uploaded path + preview URL). */
  editRecastRefFile: File | null
  editRecastRefPath: string
  editRecastRefUrl: string
  /** Explicit source-person → replacement mappings in stable SCAIL color order. */
  editRecastMappings: RecastCharacterMapping[]
  setEditRecastMappings: (mappings: RecastCharacterMapping[]) => void
  /** True when the reference preserves the selected source frame's layout. */
  editRecastRefAligned: boolean
  /** Remove unrelated reference scenery before SCAIL-2 encodes identity. */
  editRecastIsolateReference: boolean
  /** Derive a tighter same-character identity view when none is supplied. */
  editRecastAutoFaceDetail: boolean
  /** Rewrite and append Maestro's Recast identity/scene prompt guidance. */
  editRecastEnhancePrompt: boolean
  /** Strict source-pixel composite outside the tracked Recast target. */
  editRecastProtectBystanders: boolean
  /** Native SCAIL-2 color mapping for other visible identities. */
  editRecastPreserveBystanders: boolean
  /** Apply the official SCAIL-2 replacement Relighting LoRA. */
  editRecastUseRelighting: boolean
  /** Spatial quality profile, independent from the selected SCAIL-2 model. */
  editRecastResolutionProfile: ScailResolutionProfile
  setEditRecastRef: (file: File | null, path: string, url: string, aligned?: boolean) => void
  /** Round-trip marker for the "Edit Anchor in Image Mode" workflow.
   *  Populated when the user clicks "Edit Start" or "Edit End" on a
   *  boundary anchor slot. A banner at the top of the sidebar lets them
   *  apply the latest Image-mode output to that single anchor, then
   *  return to Edit Anything. Each anchor is its own independent
   *  round-trip — start and end can't both be in flight at once, but
   *  the user does them sequentially. */
  editReturnTarget: {
    /** Which anchor slot we're populating on return. */
    anchor: 'start' | 'end' | 'recast' | 'repaint' | 'animate' | 'remake'
      previousImages?: string[]
      savedResolutionPreset?: ResolutionPreset
      /** Absolute source-video timestamp for a Remake keyframe round-trip. */
      frameSeconds?: number
    /** The pre-extracted source frame at the corresponding trim handle.
     *  This is the frame the user is editing in Image mode; if they
     *  cancel without applying, no anchor is set and the model falls
     *  back to extracting this same frame at generation time. */
    framePath: string
    /** The clip the user came from, so we can re-link them on return. */
    clipPath: string
    startTime: number
    endTime: number
    /** User's image-mode reference images / type before we hijacked the
     *  slot for the round-trip — restored on return so we don't nuke
     *  their existing image-mode workflow state. */
    savedImageRefs: File[]
    savedImageRefType: string
  } | null
  setEditAnythingStartAnchor: (path: string | null) => void
  setEditAnythingEndAnchor: (path: string | null) => void
  /** Extract one boundary frame from the source clip and switch the
   *  sidebar to Studio Image mode (using the proper setGenerationMode
   *  so the model + LoRA + image-mode params all swap correctly) with
   *  that frame loaded as image_start. */
  sendFrameToImageMode: (which: 'start' | 'end' | 'recast' | 'repaint' | 'animate' | 'remake', frameSeconds?: number) => Promise<void>
  /** Apply the latest Image-mode output to the requested anchor/reference,
   *  then return to Edit Anything or Recast. */
  applyOutputAsAnchor: () => Promise<void>
  /** Skip applying — return to Edit Anything with the anchor unset
   *  (model will fall back to source-extracted frame at generation time,
   *  giving the morph-from-source effect when only the OTHER anchor is
   *  set). */
  skipAnchorPhase: () => void
  /** Cancel the round-trip and return to Edit Anything. Same effect as
   *  skipAnchorPhase, but exposed separately for UI clarity. */
  cancelAnchorReturn: () => void
  editRetakeEngine: 'native' | 'legacy'
  editRegenerateAudio: boolean
  editSamTarget: string  // separate SAM segmentation target (noun phrase)
  editInvertMask: boolean  // invert SAM mask (select everything EXCEPT the target)
  editMasksPath: string | null  // cached SAM mask for inpaint
  editMaskPreview: string | null
  editDetectedTarget: string
  // Continue video state
  continueVideo: File | null
  continueVideoPath: string
  continueVideoUrl: string
  continueVideoDuration: number
  setContinueVideo: (file: File, path: string, url: string, duration: number) => void
  clearContinueVideo: () => void
  // Per-sub-mode working sets (Studio Video). Keyed by image_mode
  // (0 Frames / 2 Multi-Shot / 3 Extend / 4 Blend) — each sub-mode keeps
  // its own prompt, input tiles, and settings. See setParam('image_mode').
  videoSubModeStash: Partial<Record<number, VideoSubModeStash>>
  // Blend state
  blendClipA: File | null
  blendClipAPath: string
  blendClipAUrl: string
  blendClipADuration: number
  blendClipB: File | null
  blendClipBPath: string
  blendClipBUrl: string
  blendClipBDuration: number
  blendTransitionSec: number
  blendStrengthA: number
  blendStrengthB: number
  /** Seconds of Clip A's overlap tail used as video_source (motion prefix) for VE mode.
   *  0 = pure SE (single start-frame anchor, no motion continuity from A).
   *  1-2 = model extrapolates A's motion through the blend. */
  blendMotionPrefixSec: number
  /** Seconds of Clip B's overlap head used as video_end (motion suffix) —
   *  symmetric counterpart to motion prefix. 0 = single still anchor at
   *  blend end. 1-2 = model lands at B with real jogger stride/speed. */
  blendMotionSuffixSec: number
  /** input_video_strength for the VE anchors (video_source + image_end).
   *  1.0 = hard-lock both anchors → model averages between them (crossfade).
   *  0.5-0.8 = weaker anchors, model invents motion in between. */
  blendAnchorStrength: number
  setBlendClipA: (file: File, path: string, url: string, duration: number) => void
  setBlendClipB: (file: File, path: string, url: string, duration: number) => void
  clearBlendClipA: () => void
  clearBlendClipB: () => void
  setBlendTransitionSec: (sec: number) => void
  setBlendStrengthA: (v: number) => void
  setBlendStrengthB: (v: number) => void
  setBlendMotionPrefixSec: (v: number) => void
  setBlendMotionSuffixSec: (v: number) => void
  setBlendAnchorStrength: (v: number) => void
  blendMode: 'insert' | 'overlap'
  blendOverlapSec: number
  setBlendMode: (mode: 'insert' | 'overlap') => void
  setBlendOverlapSec: (sec: number) => void
  // Outpaint state
  // Padding kept in pixels (server contract: pad_top/bottom/left/right).
  // The new OutpaintCanvas computes these from canvas aspect + video position
  // on submit, but the store still surfaces the raw values so legacy callers
  // and metadata sidecars stay compatible.
  outpaintPadding: { top: number; bottom: number; left: number; right: number }
  setOutpaintPadding: (padding: { top: number; bottom: number; left: number; right: number }) => void
  outpaintResolutionPreset: 'auto' | '480p' | '540p' | '720p' | '1080p'
  setOutpaintResolutionPreset: (preset: 'auto' | '480p' | '540p' | '720p' | '1080p') => void
  // Canvas aspect ratio for the outpaint composer. 'source' means keep the
  // source clip's native aspect (no canvas extension — only useful when the
  // user wants to outpaint a single side via drag).
  outpaintAspect: '16:9' | '9:16' | '1:1' | '4:3' | '3:4' | 'source'
  setOutpaintAspect: (a: '16:9' | '9:16' | '1:1' | '4:3' | '3:4' | 'source') => void
  // Video frame position+size inside the canvas, normalized to canvas
  // dimensions (0–1). Default = centered, fully fit (no crop). User drags
  // to reposition; resize handles scale the source within the canvas.
  outpaintVideoBox: { x: number; y: number; w: number; h: number }
  setOutpaintVideoBox: (box: { x: number; y: number; w: number; h: number }) => void
  // Film-strip trim times (seconds). When end > start, server pre-trims
  // the source via ffmpeg before outpainting.
  outpaintTrimStart: number
  outpaintTrimEnd: number
  setOutpaintTrimStart: (t: number) => void
  setOutpaintTrimEnd: (t: number) => void
  outpaintSourcePreservation: number
  setOutpaintSourcePreservation: (v: number) => void
  outpaintLoraStrength: number
  setOutpaintLoraStrength: (v: number) => void
  // Official LTX-2.3 binary-mask conditioning plus multiscale source blend.
  // Enabled by default; false keeps the legacy black-sentinel path for A/B.
  outpaintMaskPreserving: boolean
  setOutpaintMaskPreserving: (v: boolean) => void
  outpaintPreserveSourceAudio: boolean
  setOutpaintPreserveSourceAudio: (v: boolean) => void
  // Lock source pixels: composite original source clip back into the source
  // rectangle of the outpainted output (post-process ffmpeg overlay).
  // Default OFF — the model's regenerated source area actually preserves
  // lip detail well, and a hard overlay creates a visible rectangle seam.
  // Kept for opt-in use cases that need pixel-perfect source area.
  outpaintLockSourcePixels: boolean
  setOutpaintLockSourcePixels: (v: boolean) => void
  // Trim sliding-window smear: cut the per-window-overlap frames at the
  // window 1→2 boundary in the output, where the IC-LoRA's prefix
  // conditioning produces a constant ~9-frame lag for the rest of the
  // clip. Default ON — fixes lip sync on multi-window outpaint.
  outpaintTrimSmear: boolean
  setOutpaintTrimSmear: (v: boolean) => void
  // Sliding-window controls for long-clip outpainting (auto-engages when
  // total_frames > windowSize). 0 = use model default (LTX-2: 241 frames).
  outpaintWindowSize: number
  setOutpaintWindowSize: (v: number) => void
  outpaintWindowOverlap: number
  setOutpaintWindowOverlap: (v: number) => void
  setEditVideoPath: (path: string) => void
  setEditVideo: (file: File | null, path: string, url: string, duration: number, resolution: string) => void
  clearEditVideo: () => void
  audioSubMode: import('../types').AudioSubMode
  setAudioSubMode: (mode: import('../types').AudioSubMode) => void
  // Music mode (ACE-Step): describe + LLM writes, or type Style/Lyrics directly.
  musicDescription: string
  setMusicDescription: (s: string) => void
  musicInstrumental: boolean
  setMusicInstrumental: (b: boolean) => void
  selectedModelPerAudioSubMode: Partial<Record<import('../types').AudioSubMode, string>>
  /** Step choices are independent for each model and survive restarts. */
  inferenceStepsPerModel: Record<string, number>
  kreaIdentitySettingsPerModel: Record<string, KreaIdentitySettings>
  /** H3 accelerations live outside per-mode params so visiting Audio/Image
   *  cannot erase the user's Video optimization choices. */
  h3OptimizationPreferences: {
    override_attention: '' | 'sol' | 'sla' | 'veda' | 'sdpa' | 'sage2'
    skip_steps_cache_type: '' | 'first_block'
    skip_steps_multiplier?: number
    skip_steps_start_step_perc?: number
  }
  selectedModelPerMode: Partial<Record<GenerationMode, string>>
  savedLoraPerMode: Partial<Record<GenerationMode, { activated_loras: string[]; loras_multipliers: string; loraWeights: Record<string, number[]>; availableLoras: string[] }>>
  savedParamsPerMode: Partial<Record<GenerationMode, SavedModeParams>>
  savedPromptPerMode: Partial<Record<string, string>>
  /** Snapshot of lora_id → filename loaded from localStorage at boot.
   *  Used by `refreshLoraIdMap` reconciliation to rewrite filenames that
   *  changed since save (LoRA version updates). Internal-only; not part
   *  of the persisted runtime state. */
  _loraFilenameSnapshotAtLoad?: Record<string, string>

  // Generation params
  params: GenerateParams
  setParam: <K extends keyof GenerateParams>(key: K, value: GenerateParams[K]) => void
  setParams: (partial: Partial<GenerateParams>) => void

  // UI state
  settingsOpen: boolean
  toggleSettings: () => void
  setSettingsOpen: (open: boolean) => void
  sidebarOpen: boolean
  toggleSidebar: () => void
  setSidebarOpen: (open: boolean) => void

  // Theme — see lib/theme.ts. Two-dimensional: a dark/light/auto mode
  // plus a theme family (each family has a dark and a light variant).
  // Persisted to localStorage; an inline script in index.html applies
  // the resolved theme to <html> BEFORE React mounts to avoid a flash
  // of the default theme.
  themePrefs: ThemePrefs
  setThemeMode: (mode: ThemeMode) => void
  setThemeFamily: (family: FamilyId) => void

  // Retake Dialog
  retakeDialogOpen: boolean
  retakeSourceFile: string | null
  retakeSourceWorkspace?: string
  retakeSourcePath?: string
  openRetakeDialog: (filename: string, workspace?: string, path?: string) => void
  closeRetakeDialog: () => void

  // CivitAI LoRA Browser
  // Director Pipeline Dashboard
  dashboardOpen: boolean
  dashboardPipelineList: PipelineListItem[]
  dashboardSelectedPipeline: SavedPipelineState | null
  dashboardLoading: boolean
  setDashboardOpen: (open: boolean) => void
  loadPipelineList: () => Promise<void>
  loadSavedPipeline: (pid: string) => Promise<void>
  tagClip: (pid: string, clipIndex: number, tag: string | null) => Promise<void>
  startPipelineRepair: (pid: string) => Promise<PipelineRepairState>
  cancelPipelineRepair: (pid: string) => Promise<PipelineRepairState>
  pollPipelineRepair: (pid: string, operationId: string) => void
  rerunClipImage: (pid: string, clipIndex: number, prompt?: string) => Promise<unknown>
  rerunClipVideo: (pid: string, clipIndex: number, prompt?: string) => Promise<unknown>
  rejoinPipelineClips: (pid: string) => Promise<unknown>
  resumePipeline: (pid: string) => Promise<void>
  reattachDirectorPipeline: (pid: string, focusDirector?: boolean) => Promise<void>
  deletePipeline: (pid: string) => Promise<void>
  loadDirectorFromPipeline: (pid: string) => Promise<void>
  directorQueue: DirectorQueueState | null
  directorQueueLoading: boolean
  /** Held entry currently open in the Director editor, if any. */
  directorQueueEditingEntryId: string | null
  loadDirectorQueue: () => Promise<void>
  loadDirectorQueueEntry: (entryId: string) => Promise<void>
  startDirectorQueue: () => Promise<void>
  pauseDirectorQueue: () => Promise<void>
  removeDirectorQueueEntry: (entryId: string, completedOnly?: boolean) => Promise<void>
  moveDirectorQueueEntry: (entryId: string, direction: number) => Promise<void>
  queueCurrentDirectorPipeline: () => Promise<void>

  // Recipes (one-click Studio presets)
  recipesOpen: boolean
  setRecipesOpen: (open: boolean) => void
  recipes: import('../api/client').RecipeCard[]
  recipesLoading: boolean
  loadRecipes: () => Promise<void>
  applyRecipe: (id: string, promptOverride?: string) => Promise<{ missing: import('../api/client').RecipeLora[] }>
  saveRecipeFromOutput: (outputName: string, name: string, description: string, nsfw: boolean, workspace?: string) => Promise<void>
  deleteRecipe: (id: string) => Promise<void>
  downloadRecipeLora: (lora: import('../api/client').RecipeLora, modelType: string) => Promise<void>

  loraBrowserOpen: boolean
  loraBrowserArch: string | null
  loraBrowserDefaultDir: string | null
  setLoraBrowserOpen: (open: boolean, arch?: string) => void
  setLoraBrowserDefaultDir: (dir: string | null) => void
  civitSearchResults: CivitAIModel[]
  civitSearchCursor: string | null
  civitSearchLoading: boolean
  civitSearchError: string | null
  civitSelectedModel: CivitAIModel | null
  civitDownloads: CivitAIDownload[]
  searchCivitAI: (params: Record<string, unknown>, append?: boolean) => Promise<void>
  selectCivitAIModel: (modelId: number) => Promise<void>
  clearCivitSelection: () => void
  startCivitAIDownload: (params: Record<string, unknown>) => Promise<void>
  pollCivitAIDownloads: () => void
  useCivitAIAssetInStudio: (modelType: string, asset?: { adapter?: string; artistId?: string }) => Promise<void>

  // Models & families (from API)
  families: ModelFamily[]
  models: ModelDef[]
  loadModels: (options?: { catalogOnly?: boolean; recoverOnly?: boolean }) => Promise<void>
  modelsLoaded: boolean
  modelsLoading: boolean
  modelsLoadError: string | null

  // Model visibility (favorites)
  enabledModels: Set<string>
  modelVisibilityOverrides: ModelVisibilityOverrides
  toggleModelEnabled: (modelType: string, scope?: ModelVisibilityScope) => void
  resetEnabledModels: (scope?: ModelVisibilityScope) => void
  setAllModelsEnabled: (enabled: boolean) => void
  /** Bulk-toggle a list of models (family-level enable/disable, issue #14). */
  setModelsEnabled: (modelTypes: string[], enabled: boolean, scope?: ModelVisibilityScope) => void
  // ModelSelector "+N more" hint → open Settings and expand Enabled Models.
  modelVisibilityFocus: ModelVisibilityScope | null
  openModelVisibility: (mode: ModelVisibilityScope) => void
  clearModelVisibilityFocus: () => void

  // Resolution helpers
  resolutionPreset: ResolutionPreset
  setResolutionPreset: (preset: ResolutionPreset) => void
  aspectRatio: AspectRatio
  setAspectRatio: (ratio: AspectRatio) => void

  // Duration
  durationSeconds: number
  setDurationSeconds: (s: number) => void

  // Sliding window
  slidingWindowSeconds: number
  setSlidingWindowSeconds: (s: number) => void
  slidingWindowOverlap: number
  setSlidingWindowOverlap: (frames: number) => void
  slidingWindowLocked: boolean
  /** In-memory ownership of the window geometry loaded from a Director clip. */
  restoredWindowSelectionKey: string | null
  setSlidingWindowLocked: (locked: boolean) => void
  setH3ExtendedDuration: (enabled: boolean) => void
  /** Durable H3 pass lengths keyed by exact model type and resolution. */
  h3WindowOverrides: Record<string, number>
  saveH3WindowOverride: (modelType: string, resolution: string, frames: number) => void
  clearH3WindowOverride: (modelType: string, resolution: string) => void

  // Real frame rate of the uploaded guide/control video (probed server-side
  // at upload). Used by force_fps="control" models (SCAIL-2 class) to
  // convert durationSeconds to frames at the rate the output will actually
  // play at, instead of the model's nominal fps.
  guideVideoFps: number | null
  setGuideVideoFps: (fps: number | null) => void

  // Output count
  outputCount: number
  setOutputCount: (n: number) => void

  // Image uploads
  startImage: File | null
  endImage: File | null
  setStartImage: (f: File | null) => void
  setEndImage: (f: File | null) => void

  // Source media for Image Edit/Inpaint/Outpaint.
  imageWorkflowSourceFile: File | null
  imageWorkflowSourcePath: string
  imageWorkflowSourceUrl: string
  setImageWorkflowSource: (source: { file: File | null; path: string; url: string } | null) => void
  imageWorkflowMaskFile: File | null
  imageWorkflowMaskPath: string
  imageWorkflowMaskUrl: string
  setImageWorkflowMask: (source: { file: File | null; path: string; url: string } | null) => void
  imageOutpaintPadding: { top: number; bottom: number; left: number; right: number }
  setImageOutpaintPadding: (side: 'top' | 'bottom' | 'left' | 'right', value: number) => void
  resetImageOutpaintPadding: () => void

  // Image references (for models with image_ref_choices)
  imageRefs: File[]
  imageRefType: string
  removeBackgroundRefs: boolean
  addImageRef: (file: File) => void
  removeImageRef: (index: number) => void
  reorderImageRefs: (from: number, to: number) => void
  setImageRefType: (type: string) => void
  setRemoveBackgroundRefs: (v: boolean) => void

  // Post-processing (shared for Studio mode)
  spatialUpsampling: string
  setSpatialUpsampling: (v: string) => void
  filmGrainIntensity: number
  setFilmGrainIntensity: (v: number) => void
  filmGrainSaturation: number
  setFilmGrainSaturation: (v: number) => void

  // Voice clone postprocessing (SeedVC). Replaces 1 or 2 voices in
  // a generated video's audio with user-supplied reference voice(s).
  // Applied after generation as a postprocessing step. See
  // app/postprocessing/voice_clone.py for backend logic.
  voiceCloneEnabled: boolean
  setVoiceCloneEnabled: (v: boolean) => void
  voiceCloneMode: 'single' | 'two'
  setVoiceCloneMode: (v: 'single' | 'two') => void
  // Up to 2 reference voices. Each entry tracks the uploaded filename
  // (display) + the server-side path the backend uses.
  voiceCloneRefs: { filename: string; path: string }[]
  setVoiceCloneRef: (index: number, ref: { filename: string; path: string } | null) => void

  // ── Tools area (standalone post-processing on an existing clip) ──────
  // Apply a finishing pass to any gallery output or uploaded clip,
  // independent of a generation. See ToolsPanel.tsx + /api/v1/tools/*.
  toolsTool: 'upscale' | 'film_grain' | 'revoice'
  setToolsTool: (t: 'upscale' | 'film_grain' | 'revoice') => void
  toolsUpscaleMedia: 'image' | 'video'
  setToolsUpscaleMedia: (media: 'image' | 'video') => void
  /** Gallery filename (resolved against the workspace) OR an absolute upload path. */
  toolsSourcePath: string | null
  toolsSourceName: string | null
  toolsSourceUrl: string | null
  setToolsSource: (src: { path: string; name: string; url: string | null } | null) => void
  toolsUpscaleMethod: string
  setToolsUpscaleMethod: (m: string) => void
  toolsRevoiceMode: 'single' | 'two'
  setToolsRevoiceMode: (m: 'single' | 'two') => void
  toolsRevoiceRefs: ({ filename: string; path: string } | null)[]
  setToolsRevoiceRef: (index: number, ref: { filename: string; path: string } | null) => void
  runTool: () => Promise<void>
  /** Gallery one-click: upscale a specific clip now, with the configured method. */
  quickUpscaleClip: (name: string, url: string | null) => Promise<void>
  /** Gallery one-click: load a clip into the Tools panel for a tool that needs
   *  setup before running (e.g. revoice needs voice references), and switch to it. */
  sendClipToTools: (name: string, url: string | null, tool: 'upscale' | 'film_grain' | 'revoice') => void

  // Director-mode post-processing (separate image/video)
  directorImageSpatialUpsampling: string
  setDirectorImageSpatialUpsampling: (v: string) => void
  directorImageFilmGrainIntensity: number
  setDirectorImageFilmGrainIntensity: (v: number) => void
  directorImageFilmGrainSaturation: number
  setDirectorImageFilmGrainSaturation: (v: number) => void
  directorVideoSpatialUpsampling: string
  setDirectorVideoSpatialUpsampling: (v: string) => void
  directorVideoFilmGrainIntensity: number
  setDirectorVideoFilmGrainIntensity: (v: number) => void
  directorVideoFilmGrainSaturation: number
  setDirectorVideoFilmGrainSaturation: (v: number) => void
  directorVideoSelfRefiner: number
  setDirectorVideoSelfRefiner: (v: number) => void
  directorAudioScale: number
  setDirectorAudioScale: (v: number) => void

  // Audio guide (pre-filled by Director or manual upload)
  audioGuideFilename: string | null
  setAudioGuideFilename: (name: string | null) => void
  audioGuide2Filename: string | null
  setAudioGuide2Filename: (name: string | null) => void
  ttsSpeakerName1: string
  ttsSpeakerName2: string
  ttsSpeakerNamesManual: boolean
  setTtsSpeakerName1: (name: string) => void
  setTtsSpeakerName2: (name: string) => void
  _autoParseSpkeakerNames: (text: string, force?: boolean) => void
  // Dynamic multi-speaker (1-6 voices)
  ttsVoiceCount: number  // 0=text only, 1-6=voice clone count
  ttsVoices: TtsVoice[]
  setTtsVoiceCount: (count: number) => void
  setTtsVoiceName: (index: number, name: string) => void
  setTtsVoiceFile: (index: number, filename: string | null, path: string | null) => void
  setTtsVoiceCharacter: (index: number, character: SavedOmniCharacter) => void
  addTtsVoice: () => void
  removeTtsVoice: (index: number) => void

  // Multi-clip state
  clips: MultiClip[]
  singlePromptMode: boolean
  setClipPrompt: (index: number, prompt: string) => void
  setClipStartImage: (index: number, file: File | null) => void
  setSinglePromptMode: (v: boolean) => void
  syncClipCount: () => void

  // Generation state (queue)
  jobs: GenerationJob[]
  isGenerating: boolean
  startGeneration: (mode?: 'now' | 'queue') => Promise<void>
  startStudioQueue: () => Promise<void>
  stopGeneration: (jobId?: string) => void
  dismissJob: (jobId: string) => void
  clearCompletedJobs: () => Promise<void>
  reconnectJobs: (confirmedJob?: GenerationJob) => Promise<void>

  // LoRA state
  availableLoras: string[]
  lorasLoading: boolean
  loraWeights: Record<string, number[]>
  /** Map of LoRA filename → stable lora_id (e.g. `civitai:12345` for a
   *  CivitAI-sourced LoRA, `local:foo.safetensors` for hand-installed).
   *  Populated from /api/v1/loras/installed at boot and refreshed when
   *  LoRAs are added/removed. Used by the localStorage persistence layer
   *  to write update-resilient keys. */
  loraIdByFilename: Record<string, string>
  /** Reverse: lora_id → current filename. Used by reconciliation to
   *  detect when a saved filename has been renamed by a LoRA update. */
  filenameByLoraId: Record<string, string>
  /** Refresh `loraIdByFilename` / `filenameByLoraId` from the backend.
   *  Triggers reconciliation of savedLoraPerMode against the fresh map. */
  refreshLoraIdMap: () => Promise<void>
  loadLoras: (modelType: string) => Promise<void>
  toggleLora: (filename: string) => void
  /** Ensure the LTX-2.3 transition LoRA is downloaded and activated for
   *  blend mode. Called when blend mode is opened. Idempotent: no-op if
   *  the LoRA is already installed and activated. */
  ensureTransitionLoraForBlend: () => Promise<void>
  /** Ensure the Alissonerdx Edit Anything LoRA is downloaded. Called when
   *  the Edit Anything sub-mode is opened. Idempotent — no-op if already
   *  installed. Unlike the transition LoRA, this one is activated
   *  server-side by the /api/v1/edit-anything endpoint, not client-side,
   *  so the user's global LoRA list isn't touched. */
  ensureEditAnythingLora: () => Promise<void>
  setLoraWeight: (filename: string, phaseIndex: number, value: number) => void

  // Presets
  presets: import('../api/client').GenerationPreset[]
  presetsLoading: boolean
  loadPresets: () => Promise<void>
  savePreset: (name: string) => Promise<void>
  loadPreset: (preset: import('../api/client').GenerationPreset) => void
  deletePreset: (id: string) => Promise<void>

  // Model options
  modelOptions: ModelOptions | null
  modelOptionsLoading: boolean
  loadModelOptions: (modelType: string, preserveEditsSince?: GenerateParams) => Promise<void>

  // System config
  systemConfig: SystemConfig | null
  systemConfigLoading: boolean
  loadSystemConfig: () => Promise<void>
  updateSystemConfig: (partial: Partial<SystemConfig>) => Promise<void>

  // Hardware detect — populated lazily when Settings → System opens.
  // Shared between AutoPerformanceCard (the readout) and the rest of
  // the System panel (e.g. the VRAM coefficient subtext that needs to
  // know the user's actual VRAM size, not a hardcoded 24GB).
  systemDetect: SystemDetectResponse | null
  loadSystemDetect: () => Promise<void>
  systemStats: SystemStats | null
  loadSystemStats: () => Promise<void>

  // Settings tab
  settingsTab: SettingsTab
  setSettingsTab: (tab: SettingsTab) => void

  // Select model (triggers side effects)
  explicitKreaBase: string | null
  kreaPickerError: string
  selectKreaCheckpoint: (modelType: string) => Promise<void>
  selectModel: (modelType: string, preserveEditsSince?: GenerateParams, explicitKreaBase?: boolean) => void

  // Workspaces
  workspaces: Array<{ name: string; path: string; file_count?: number }>
  activeWorkspace: string
  /** Gallery is showing the virtual "Uploads" view (browse-only — the
   *  server-side active workspace, and where generations save, is
   *  untouched). Entered via switchWorkspace('__uploads__'). */
  browsingAllFolders: boolean
  browsingUploads: boolean
  loadWorkspaces: () => Promise<void>
  switchWorkspace: (name: string) => Promise<void>
  createWorkspace: (name: string) => Promise<void>
  deleteWorkspace: (name: string) => Promise<void>

  // Storage Manager overlay
  storageDashboardOpen: boolean
  setStorageDashboardOpen: (open: boolean) => void

  // Worlds panel visibility is transient; the feature opt-in is server-backed.
  worldsOpen: boolean
  setWorldsOpen: (open: boolean) => void

  // LoRA picker sort order — store-backed (not per-component state) so
  // simultaneously mounted pickers (e.g. Director's Image + Video
  // accordions) stay in sync; persisted to localStorage.
  loraPickerSort: 'name' | 'newest'
  setLoraPickerSort: (sort: 'name' | 'newest') => void
  loraAccelerationFilter: LoraAccelerationFilter
  setLoraAccelerationFilter: (filter: LoraAccelerationFilter) => void

  // Outputs
  outputs: OutputFile[]
  outputsCursor: string | null
  outputsTotal: number
  /** Expanded Director shot rows cached by workspace + pipeline id. */
  directorGalleryGroups: DirectorGalleryGroups
  setDirectorGalleryGroupExpanded: (parent: OutputFile, expanded: boolean, refresh?: boolean) => Promise<void>
  refreshDirectorGalleryGroups: (pipelineId: string) => Promise<void>
  setGalleryOutputFavorite: (name: string, workspace: string | undefined, favorite: boolean) => void
  removeOutputFromGallery: (output: OutputFile, preferredIndex?: number) => void
  selectedOutput: number
  setSelectedOutput: (i: number) => void
  mediaFilter: MediaFilter
  outputSearchQuery: string
  setMediaFilter: (f: MediaFilter) => void
  setOutputSearchQuery: (q: string) => void
  filteredOutputs: () => OutputFile[]
  outputsLoading: boolean
  galleryInitializing: boolean
  loadOutputs: () => Promise<void>
  loadMoreOutputs: () => Promise<void>
  refreshOutputs: () => Promise<void>
  toggleFavorite: (name: string, workspace?: string) => Promise<void>

  // Output metadata (lazy-loaded for selected output)
  selectedOutputMeta: OutputMetadata | null
  metadataLoading: boolean
  loadOutputMetadata: (name: string, workspace?: string) => Promise<void>
  loadSettingsFromOutput: () => Promise<void>
  rerollGeneration: () => Promise<void>
  deleteSelectedOutput: (target?: OutputFile) => Promise<{ ok: boolean; error?: string }>
  rejoinClipGroup: (groupId: string, workspace?: string) => Promise<void>

  // Services config
  servicesConfig: ServicesConfig | null
  servicesConfigLoading: boolean
  loadServicesConfig: () => Promise<void>
  updateServicesConfig: (partial: Partial<ServicesConfig>, options?: { throwOnError?: boolean }) => Promise<void>

  // LLM state
  llmStatus: LlmStatus | null
  llmLoading: boolean
  llmModels: LlmModelOption[]
  loadLlmStatus: () => Promise<void>
  loadLlmModels: () => Promise<void>
  loadLlm: () => Promise<void>
  unloadLlm: () => Promise<void>

  // Prompt enhancement
  isEnhancing: boolean
  promptEnhanceError: string | null
  /** null follows the saved default; a boolean overrides only the next submission. */
  enhanceOnGeneration: boolean | null
  enhanceOnGenerationDefault: boolean
  enhanceOnGenerationRevision: number
  setEnhanceOnGeneration: (enabled: boolean) => void
  setEnhanceOnGenerationDefault: (enabled: boolean) => void
  enhancePrompt: (ttsMode?: string, planningStyle?: 'faithful' | 'creative' | 'adaptive', retryFlaggedWindows?: boolean) => Promise<void>
  h3WindowPlan: H3WindowPlan | null
  updateH3WindowPrompt: (index: number, prompt: string) => void
  clearH3WindowPlan: () => void

  // Director (Music Video Director)
  sidebarMode: AppMode
  directorStep: 'upload' | 'analyze' | 'structure' | 'style' | 'plan' | 'review' | 'generate_images' | 'plan_video' | 'review_video'
  directorAudioFile: File | null
  directorAudioPath: string | null
  directorAnalysis: AudioAnalysisResult | null
  directorPlannedClips: PlannedClip[]
  /** Whether lyric meaning may influence visual scenes and story. Timing and lip-sync still use lyrics when this is off. */
  directorUseLyricsContext: boolean
  setDirectorUseLyricsContext: (enabled: boolean) => void
  directorExpectedSingerCount: number | null
  setDirectorExpectedSingerCount: (count: number | null) => void
  directorMusicClipSeconds: number | null
  setDirectorMusicClipSeconds: (seconds: number | null) => void
  directorEnergyBias: number | null
  directorClipPlans: ClipPlan[]
  directorSceneDescription: string
  directorLoading: boolean
  /** Sub-status for the current loading phase (e.g. "Loading
   *  transcription model (first use downloads ~300MB)..."). Set by
   *  the analyze polling loop in directorUploadAndAnalyze; read by
   *  the sidebar loading spinner. Falls back to a default like
   *  "Analyzing audio..." in the UI when null. */
  directorLoadingMessage: string | null
  directorAudioPreview: import('../types').LiveAudioPreview | null
  directorError: string | null
  directorReferenceImage: File | null
  directorReferenceImagePath: string | null
  /** Ordered mixed-media references used by H3 Omni Director projects. */
  directorH3References: MiniMaxH3Reference[]
  directorH3ReferenceDetail: 'match' | 'max' | 'ptd768'
  setDirectorH3References: (references: MiniMaxH3Reference[]) => void
  setDirectorH3ReferenceDetail: (detail: 'match' | 'max' | 'ptd768') => void
  directorCharacterRefs: File[]
  directorCharacterRefPaths: string[]
  directorCharacterRefLabels: string[]
  directorLocationRefs: File[]
  directorLocationRefPaths: string[]
  directorLocationRefLabels: string[]
  directorVoiceRef: File | null
  directorVoiceRefPath: string | null
  directorIdentityGuidanceScale: number
  /** Experimental: bypass the safety check that disables ID-LoRA reference
   *  audio concatenation on the distilled LTX-2.3 pipeline. The base
   *  distilled model produces noise when ref tokens are prepended, but
   *  newer ID-LoRA variants (e.g. AviadDahan CelebVHQ-3K) claim distilled
   *  compatibility — this flag lets users test those LoRAs.
   *
   *  REMOVED 2026-05-26: Per WanGP v11.77 testing, the CelebVHQ ID-LoRA
   *  works on both dev and distilled. The block-on-distilled gate and
   *  this experimental override are both gone. The comment is preserved
   *  for historical context only. */
  setDirectorVoiceRef: (file: File | null) => void
  setDirectorIdentityGuidanceScale: (v: number) => void
  directorClipImages: DirectorClipImage[]
  /** Set or clear an optional user-supplied start image for one manually
   *  reviewed Director scene. */
  directorSetClipImage: (clipIndex: number, file: File | null) => void
  directorImageGenProgress: DirectorImageGenProgress | null
  directorSpeakers: string[]
  directorSpeakerMappings: SpeakerMapping[]
  directorAutoMode: boolean
  directorSeamless: boolean
  directorShotImageGuidance: DirectorShotImageGuidance
  /** Completed LLM stream outputs, kept so the thinking/output boxes stay
   *  in the chat history after each stage finishes instead of vanishing. */
  directorLlmLog: { stage: string; text: string }[]
  directorAppendLlmLog: (stage: string, text: string) => void
  directorSkill: DirectorSkill | null
  directorResolution: ResolutionPreset
  directorAspectRatio: AspectRatio
  /** Director-owned inference-step choices, keyed by video model. Keeping
   *  these separate from Studio prevents one surface from silently changing
   *  the other and lets each Director model retain its own valid recipe. */
  directorVideoInferenceStepsByModel: Record<string, number>
  /** Optional expert override of Director's hardware-safe native-shot cap. */
  directorVideoMaxShotFramesByModel: Record<string, number>
  /** Director-owned H3 Turbo choices, separate from Studio's active mode. */
  directorH3TurboModeByModel: Record<string, boolean>
  /** Explicit Director-owned adapter opt-in, separate from Studio. */
  directorH3ExperimentalLorasByModel: Record<string, boolean>
  /** Director-owned managed H3 Turbo checkpoint choice. */
  directorH3TurboPresetByModel: Record<string, string>
  /** Director-owned experimental H3 Sol Engine choices. */
  directorH3SolModeByModel: Record<string, boolean>
  /** SLA is independent of Sol and defaults off for ordinary Full/Pruned H3. */
  directorH3SlaModeByModel: Record<string, boolean>
  /** Director-owned experimental Veda choices, independent of Studio. */
  directorH3VedaModeByModel: Record<string, boolean>
  /** Director-owned H3 First Block Cache choices and tuning. */
  directorH3FirstBlockCacheByModel: Record<string, boolean>
  directorH3FirstBlockCacheMultiplierByModel: Record<string, number>
  directorH3FirstBlockCacheWarmupByModel: Record<string, number>
  setDirectorAutoMode: (v: boolean) => void
  setDirectorSeamless: (v: boolean) => void
  setDirectorShotImageGuidance: (v: DirectorShotImageGuidance) => void
  setDirectorSkill: (skill: DirectorSkill) => void
  setDirectorResolution: (preset: ResolutionPreset) => void
  setDirectorAspectRatio: (ratio: AspectRatio) => void
  setDirectorVideoInferenceSteps: (modelType: string, steps: number | null) => void
  setDirectorVideoMaxShotFrames: (modelType: string, frames: number | null) => void
  setDirectorH3TurboMode: (modelType: string, enabled: boolean) => void
  setDirectorH3ExperimentalLoras: (modelType: string, enabled: boolean) => void
  setDirectorH3TurboPreset: (modelType: string, presetId: string) => void
  initializeDirectorH3Turbo: (modelType: string, options: ModelOptions) => void
  setDirectorH3SolMode: (modelType: string, enabled: boolean) => void
  setDirectorH3SlaMode: (modelType: string, enabled: boolean) => void
  setDirectorH3VedaMode: (modelType: string, enabled: boolean) => void
  setDirectorH3FirstBlockCache: (modelType: string, enabled: boolean) => void
  setDirectorH3FirstBlockCacheMultiplier: (modelType: string, value: number) => void
  setDirectorH3FirstBlockCacheWarmup: (modelType: string, value: number) => void
  selectDirectorImageModel: (modelType: string) => void
  selectDirectorVideoModel: (modelType: string) => void
  directorSetLora: (mode: 'image' | 'video', activated_loras: string[], loras_multipliers: string, loraWeights: Record<string, number[]>, availableLoras: string[]) => void
  setSidebarMode: (mode: AppMode) => void
  directorSetSpeakerMapping: (speakerId: string, name: string, role: SpeakerMapping['role']) => void
  directorInsertSpeakerMention: (speakerId: string) => void
  directorUploadAndAnalyze: (file: File | WebMediaAsset) => Promise<void>
  directorReanalyzeTrack: () => Promise<void>
  // Music Video: generate-the-track source + song setup
  directorMusicSource: 'upload' | 'generate' | null
  directorMusicModel: string
  directorSongDescription: string
  directorSongInstrumental: boolean
  directorSongStyle: string
  directorSongLyrics: string
  directorSongDuration: number
  directorTrackGenerating: boolean
  setDirectorMusicSource: (s: 'upload' | 'generate' | null) => void
  setDirectorMusicModel: (modelType: string) => void
  setDirectorSongDescription: (v: string) => void
  setDirectorSongInstrumental: (v: boolean) => void
  setDirectorSongStyle: (v: string) => void
  setDirectorSongLyrics: (v: string) => void
  setDirectorSongDuration: (v: number) => void
  directorWriteSong: () => Promise<void>
  directorGenerateTrack: (mode?: 'now' | 'queue') => Promise<void>
  directorAnalyzeAndPlan: (audioPath: string, opts?: { transcribe?: boolean; lyricsHint?: string }) => Promise<void>
  directorSetEnergyBias: (bias: number | null) => Promise<void>
  directorConfirmStructure: () => void
  directorSetSceneDescription: (prompt: string) => void
  directorSetReferenceImage: (file: File | null) => void
  directorAddCharacterRef: (file: File) => void
  directorRemoveCharacterRef: (index: number) => void
  directorSetCharacterRefLabel: (index: number, label: string) => void
  directorReorderCharacterRefs: (from: number, to: number) => void
  directorAddLocationRef: (file: File) => void
  directorRemoveLocationRef: (index: number) => void
  directorSetLocationRefLabel: (index: number, label: string) => void
  directorReorderLocationRefs: (from: number, to: number) => void
  directorPlanPrompts: () => Promise<void>
  directorPlanVideoPrompts: () => Promise<void>
  directorGenerateStartImages: () => Promise<void>
  directorApplyToClips: () => void
  directorGenerate: () => void
  directorReset: () => void
  directorEditClipPlan: (index: number, field: 'video_prompt' | 'image_prompt', value: string) => void
  _uploadDirectorRefs: () => Promise<{ refImagePath: string | null; charPaths: string[]; locPaths: string[] }>

  // Short Film Director
  shortFilmCharacters: ShortFilmCharacter[]
  shortFilmPath: ShortFilmPath | null
  shortFilmTargetDuration: number
  shortFilmNarrative: boolean
  shortFilmSetCharacters: (characters: ShortFilmCharacter[]) => void
  shortFilmSetPath: (path: ShortFilmPath) => void
  shortFilmSetTargetDuration: (duration: number) => void
  shortFilmSetNarrative: (v: boolean) => void
  shortFilmUploadAndAnalyze: (file: File | WebMediaAsset) => Promise<void>
  shortFilmSetPacingBias: (bias: number | null) => Promise<void>
  shortFilmPlanPrompts: () => Promise<void>
  shortFilmPlanVideoPrompts: () => Promise<void>
  shortFilmPlanFromStory: () => Promise<void>

  // LLM streaming
  llmStreamText: string
  llmStreamDone: boolean

  // Director Pipeline (server-side)
  pipelineId: string | null
  pipelineStatus: import('../api/client').PipelineStatus | null
  pipelinePolling: boolean
  /** Source revision and stable project lineage for Open & Edit reruns. */
  directorSourcePipelineId: string | null
  directorProjectId: string | null
  startDirectorPipeline: (mode?: 'now' | 'queue') => Promise<void>
  continuePipeline: (updates?: { clip_plans?: Array<{ video_prompt: string; image_prompt: string }> }) => Promise<void>
  stopPipeline: () => Promise<void>
  pollPipelineStatus: () => void
}

const defaultParams: GenerateParams = {
  prompt: '',
  model_type: 'ltx2_22B_distilled_1_1',
  resolution: '1280x720',
  video_length: 251,
  num_inference_steps: 8,
  guidance_scale: 1.0,
  seed: -1,
  image_mode: 0,
  negative_prompt: '',
  repeat_generation: 1,
  activated_loras: [],
  loras_multipliers: '',
  source_audio_transcript_in_prompt: false,
  source_audio_transcript_for_enhancement: false,
  skip_steps_cache_type: '',
  skip_steps_multiplier: 0.08,
  skip_steps_start_step_perc: 25,
  _duration_planning_mode: 'auto',
  settings_version: 2.52,
}

async function _buildDirectorRestorePatch(
  pipeline: SavedPipelineState,
  paramsOverride?: Record<string, unknown>,
): Promise<Partial<AppState>> {
  const params = paramsOverride || _record(pipeline._params_snapshot)
  const ui = {
    ..._record(params.director_ui_snapshot),
    ..._record(pipeline.director_ui_snapshot),
  }
  const manifest = _record(pipeline.asset_manifest || params._director_asset_manifest)

  const plannedClips = (
    Array.isArray(ui.directorPlannedClips) ? ui.directorPlannedClips
      : pipeline.clips.map(clip => clip.planned_clip).filter(Boolean)
  ) as PlannedClip[]
  const clipPlans = pipeline.clips.length
    ? pipeline.clips.map(clip => {
        const raw = clip as PipelineClipState & Record<string, unknown>
        const modelContracts = Object.fromEntries(
          Object.entries(raw).filter(([key]) => key.startsWith('_director_')),
        )
        return {
          ...modelContracts,
          video_prompt: clip.video_prompt || '',
          image_prompt: clip.image_prompt || '',
          ...(clip.window_prompts?.length ? { window_prompts: clip.window_prompts } : {}),
          ...(clip.keyframe_prompts?.length ? { keyframe_prompts: clip.keyframe_prompts } : {}),
          ...(clip.window_count > 1 ? { window_count: clip.window_count } : {}),
          ...(Array.isArray(raw.visual_changes) ? { visual_changes: raw.visual_changes } : {}),
          ...(typeof raw.image_source === 'string' ? { image_source: raw.image_source } : {}),
        }
      }) as ClipPlan[]
    : (Array.isArray(ui.directorClipPlans) ? ui.directorClipPlans as ClipPlan[] : [])

  let analysis = _record(ui.directorAnalysis) as unknown as AudioAnalysisResult | null
  if (!Object.keys(_record(analysis)).length) {
    const duration = plannedClips.length
      ? Number(plannedClips[plannedClips.length - 1].end || 0)
      : Number(params.target_duration || 0)
    analysis = duration > 0 ? {
      duration,
      sample_rate: 0,
      bpm: Number(params.bpm || 0),
      beats: [],
      downbeats: [],
      sections: plannedClips.map(clip => ({
        start: clip.start,
        end: clip.end,
        label: clip.section_label || 'scene',
        energy: clip.energy || 0.5,
      })),
      onset_envelope: [],
      lyrics: Array.isArray(params.lyrics) ? params.lyrics as AudioAnalysisResult['lyrics'] : null,
      vocals_path: typeof params.audio_vocals_path === 'string' ? params.audio_vocals_path : null,
    } : null
  }

  const referencePath = typeof params.reference_image_path === 'string'
    ? params.reference_image_path
    : pipeline.reference_image_path
  const referenceServePath = _directorServePath(
    manifest, 'reference_image_path', referencePath,
  )
  const referenceName = _assetName(referencePath, 'reference.png')
  const referenceFile = await _loadDirectorImageFile(referenceServePath, referenceName)

  const characterPaths = _stringArray(
    params.character_ref_paths || pipeline.character_ref_paths,
  )
  const locationPaths = _stringArray(
    params.location_ref_paths || pipeline.location_ref_paths,
  )
  const characterFiles = await Promise.all(characterPaths.map(async (path, index) => {
    const name = _assetName(path, `character-${index + 1}.png`)
    return await _loadDirectorImageFile(
      _directorServePath(manifest, 'character_ref_paths', path, index), name,
    ) || new File([], name, { type: 'image/png' })
  }))
  const locationFiles = await Promise.all(locationPaths.map(async (path, index) => {
    const name = _assetName(path, `location-${index + 1}.png`)
    return await _loadDirectorImageFile(
      _directorServePath(manifest, 'location_ref_paths', path, index), name,
    ) || new File([], name, { type: 'image/png' })
  }))

  const clipImages = (
    await Promise.all(pipeline.clips.map(async (clip, index) => {
      if (!clip.start_image_filename) return null
      const file = await _loadDirectorImageFile(
        _directorServePath(
          manifest,
          'prepared_clip_image_paths',
          clip.start_image_filename,
          index,
        ),
        _assetName(clip.start_image_filename, `scene-${index + 1}.png`),
      )
      return {
        clipIndex: index,
        prompt: clip.image_prompt || '',
        file: file || new File([], _assetName(clip.start_image_filename, `scene-${index + 1}.png`), { type: 'image/png' }),
        filename: clip.start_image_filename,
      } satisfies DirectorClipImage
    }))
  ).filter((image): image is DirectorClipImage => image !== null)

  const audioPath = typeof params.audio_path === 'string' ? params.audio_path : null
  const audioName = typeof ui.directorAudioName === 'string'
    ? ui.directorAudioName
    : _assetName(audioPath, 'Director audio')
  const voicePath = typeof params.voice_reference === 'string' ? params.voice_reference : null
  const voiceName = typeof ui.directorVoiceRefName === 'string'
    ? ui.directorVoiceRefName
    : _assetName(voicePath, 'Voice reference')
  const persistedH3References = Array.isArray(params.minimax_h3_references)
    ? params.minimax_h3_references
        .map((raw, index): MiniMaxH3Reference | null => {
          const reference = _record(raw)
          const kind = reference.type === 'video'
            ? 'video'
            : reference.type === 'audio' ? 'audio' : 'image'
          const path = typeof reference.path === 'string' ? reference.path : ''
          if (!path) return null
          const manifestItem = _directorAssetItem(
            manifest, 'minimax_h3_references', index,
          )
          const pathAsset = _record(manifestItem.path)
          const servePath = typeof pathAsset.serve_path === 'string'
            ? pathAsset.serve_path
            : _assetName(path, '')
          const attachedPath = typeof reference.audio_path === 'string'
            ? reference.audio_path : undefined
          const attachedAsset = _record(manifestItem.audio_path)
          const restoredAttachedPath = typeof attachedAsset.path === 'string'
            ? attachedAsset.path : attachedPath
          return {
            ...(reference as unknown as MiniMaxH3Reference),
            id: typeof reference.id === 'string' && reference.id
              ? reference.id : `director-omni-${index + 1}`,
            type: kind,
            path: typeof pathAsset.path === 'string' ? pathAsset.path : path,
            filename: typeof reference.filename === 'string' && reference.filename
              ? reference.filename : _assetName(path, `${kind}-${index + 1}`),
            url: servePath ? api.getFileUrl(servePath) : undefined,
            ...(restoredAttachedPath ? { audio_path: restoredAttachedPath } : {}),
          }
        })
        .filter((reference): reference is MiniMaxH3Reference => reference !== null)
    : []

  // Older H3 Omni Director projects predate the ordered mixed-media editor.
  // Upgrade their legacy main/character/location/voice assets in memory so
  // Open & Edit immediately exposes the modern controls without rewriting the
  // saved revision until the user submits a new one.
  const directorH3References: MiniMaxH3Reference[] = [...persistedH3References]
  const isLegacyH3Omni = String(params.video_model || pipeline.video_model || '')
    .toLowerCase().startsWith('minimax_h3_ref2va')
  if (isLegacyH3Omni && directorH3References.length === 0) {
    if (referencePath) {
      directorH3References.push({
        id: 'director-omni-primary',
        type: 'image',
        path: referencePath,
        filename: referenceName,
        url: referenceServePath ? api.getFileUrl(referenceServePath) : undefined,
        role: 'the primary cast identity and appearance',
        image_intent: 'identity',
      })
    }
    characterPaths.forEach((path, index) => directorH3References.push({
      id: `director-omni-character-${index + 1}`,
      type: 'image',
      path,
      filename: _assetName(path, `character-${index + 1}.png`),
      url: (() => {
        const servePath = _directorServePath(
          manifest, 'character_ref_paths', path, index,
        )
        return servePath ? api.getFileUrl(servePath) : undefined
      })(),
      role: _stringArray(ui.directorCharacterRefLabels || params.character_ref_labels)[index]
        || `character ${index + 1}`,
      image_intent: 'identity',
    }))
    locationPaths.forEach((path, index) => directorH3References.push({
      id: `director-omni-location-${index + 1}`,
      type: 'image',
      path,
      filename: _assetName(path, `location-${index + 1}.png`),
      url: (() => {
        const servePath = _directorServePath(
          manifest, 'location_ref_paths', path, index,
        )
        return servePath ? api.getFileUrl(servePath) : undefined
      })(),
      role: _stringArray(ui.directorLocationRefLabels || params.location_ref_labels)[index]
        || `location ${index + 1}`,
      image_intent: 'scene',
    }))
    if (voicePath) {
      directorH3References.push({
        id: 'director-omni-voice',
        type: 'audio',
        path: voicePath,
        filename: voiceName,
        role: 'the primary character voice',
        audio_intent: 'voice',
      })
    }
  }
  const pipelineType = String(params.pipeline_type || pipeline.pipeline_type || 'music_video')
  const skill: DirectorSkill = pipelineType.startsWith('short_film')
    ? 'short_film'
    : (ui.directorSkill as DirectorSkill) || 'music_video'
  const shortFilmPath: ShortFilmPath | null = pipelineType === 'short_film_story'
    ? 'story'
    : pipelineType === 'short_film_audio' ? 'audio' : null
  const savedStep = typeof ui.directorStep === 'string'
    ? ui.directorStep as AppState['directorStep'] : 'style'
  const restoreStep: AppState['directorStep'] = clipPlans.length > 0
    ? 'review_video'
    : savedStep === 'plan' || savedStep === 'generate_images' || savedStep === 'plan_video'
      ? 'style'
      : savedStep

  return {
    sidebarMode: 'director',
    sidebarOpen: true,
    dashboardOpen: false,
    dashboardSelectedPipeline: pipeline,
    directorStep: restoreStep,
    directorSourcePipelineId: pipeline.pipeline_id,
    directorProjectId: pipeline.project_id || pipeline.pipeline_id,
    directorSkill: skill,
    directorUseLyricsContext: typeof ui.directorUseLyricsContext === 'boolean'
      ? ui.directorUseLyricsContext
      : typeof params.use_lyrics_context === 'boolean'
        ? params.use_lyrics_context
        : pipeline.use_lyrics_context === true,
    directorExpectedSingerCount: skill === 'music_video'
      && typeof ui.directorExpectedSingerCount === 'number'
      && Number.isInteger(ui.directorExpectedSingerCount)
      && ui.directorExpectedSingerCount >= 1
      && ui.directorExpectedSingerCount <= 6
        ? ui.directorExpectedSingerCount
        : null,
    shortFilmPath,
    directorSceneDescription: String(ui.directorSceneDescription || pipeline.scene_description || ''),
    directorAudioPath: audioPath,
    directorAudioFile: audioPath ? new File([], audioName, { type: 'audio/wav' }) : null,
    directorAnalysis: analysis,
    directorPlannedClips: plannedClips,
    directorMusicClipSeconds: typeof params.director_music_clip_seconds === "number" ? params.director_music_clip_seconds : null,
    directorEnergyBias: typeof ui.directorEnergyBias === "number" ? ui.directorEnergyBias : null,
    directorClipPlans: clipPlans,
    directorClipImages: clipImages,
    directorReferenceImage: referenceFile,
    directorReferenceImagePath: referencePath,
    directorH3References,
    directorH3ReferenceDetail: (
      params.minimax_h3_reference_detail === 'ptd768'
        ? 'ptd768'
        : (params.minimax_h3_reference_detail === 'max' ? 'max' : 'match')
    ),
    directorCharacterRefs: characterFiles,
    directorCharacterRefPaths: characterPaths,
    directorCharacterRefLabels: _stringArray(ui.directorCharacterRefLabels || params.character_ref_labels),
    directorLocationRefs: locationFiles,
    directorLocationRefPaths: locationPaths,
    directorLocationRefLabels: _stringArray(ui.directorLocationRefLabels || params.location_ref_labels),
    directorVoiceRef: voicePath ? new File([], voiceName, { type: 'audio/wav' }) : null,
    directorVoiceRefPath: voicePath,
    directorIdentityGuidanceScale: Number(ui.directorIdentityGuidanceScale || params.identity_guidance_scale || 3),
    directorSpeakers: _stringArray(ui.directorSpeakers),
    directorSpeakerMappings: Array.isArray(ui.directorSpeakerMappings)
      ? ui.directorSpeakerMappings as SpeakerMapping[] : [],
    directorAutoMode: ui.directorAutoMode == null ? pipeline.auto_mode : Boolean(ui.directorAutoMode),
    directorSeamless: ui.directorSeamless == null ? pipeline.seamless : Boolean(ui.directorSeamless),
    directorShotImageGuidance: (ui.directorShotImageGuidance || pipeline.shot_image_guidance || 'auto') as DirectorShotImageGuidance,
    directorLlmLog: Array.isArray(ui.directorLlmLog)
      ? ui.directorLlmLog as { stage: string; text: string }[]
      : (pipeline.llm_log?.passes || []).map(pass => ({ stage: pass.pass, text: pass.response_text })),
    directorResolution: (ui.directorResolution || pipeline.director_resolution_preset || '720p') as ResolutionPreset,
    directorAspectRatio: (ui.directorAspectRatio || pipeline.director_aspect_ratio || '16:9') as AspectRatio,
    directorVideoInferenceStepsByModel: _record(ui.directorVideoInferenceStepsByModel) as Record<string, number>,
    directorVideoMaxShotFramesByModel: _record(ui.directorVideoMaxShotFramesByModel) as Record<string, number>,
    directorH3TurboModeByModel: _record(ui.directorH3TurboModeByModel) as Record<string, boolean>,
    directorH3ExperimentalLorasByModel: {
      ...(params.video_model ? {
        [String(params.video_model)]: _record(params.video_params).minimax_h3_experimental_loras === true,
      } : {}),
      ..._record(ui.directorH3ExperimentalLorasByModel),
    } as Record<string, boolean>,
    directorH3TurboPresetByModel: _record(ui.directorH3TurboPresetByModel) as Record<string, string>,
    directorH3SolModeByModel: _record(ui.directorH3SolModeByModel) as Record<string, boolean>,
    directorH3SlaModeByModel: _record(ui.directorH3SlaModeByModel) as Record<string, boolean>,
    directorH3VedaModeByModel: _record(ui.directorH3VedaModeByModel) as Record<string, boolean>,
    directorH3FirstBlockCacheByModel: _record(ui.directorH3FirstBlockCacheByModel) as Record<string, boolean>,
    directorH3FirstBlockCacheMultiplierByModel: _record(ui.directorH3FirstBlockCacheMultiplierByModel) as Record<string, number>,
    directorH3FirstBlockCacheWarmupByModel: _record(ui.directorH3FirstBlockCacheWarmupByModel) as Record<string, number>,
    directorImageSpatialUpsampling: String(ui.directorImageSpatialUpsampling ?? params.image_spatial_upsampling ?? ''),
    directorImageFilmGrainIntensity: Number(ui.directorImageFilmGrainIntensity ?? params.image_film_grain_intensity ?? 0),
    directorImageFilmGrainSaturation: Number(ui.directorImageFilmGrainSaturation ?? params.image_film_grain_saturation ?? 0.5),
    directorVideoSpatialUpsampling: String(ui.directorVideoSpatialUpsampling ?? params.video_spatial_upsampling ?? ''),
    directorVideoFilmGrainIntensity: Number(ui.directorVideoFilmGrainIntensity ?? params.video_film_grain_intensity ?? 0),
    directorVideoFilmGrainSaturation: Number(ui.directorVideoFilmGrainSaturation ?? params.video_film_grain_saturation ?? 0.5),
    directorVideoSelfRefiner: Number(ui.directorVideoSelfRefiner ?? params.video_self_refiner ?? 0),
    directorAudioScale: Number(ui.directorAudioScale ?? params.audio_scale ?? 1),
    directorMusicSource: (ui.directorMusicSource as 'upload' | 'generate' | null) || (audioPath ? 'upload' : null),
    directorMusicModel: String(ui.directorMusicModel || DEFAULT_MUSIC_MODEL),
    directorSongDescription: String(ui.directorSongDescription || ''),
    directorSongInstrumental: Boolean(ui.directorSongInstrumental),
    directorSongStyle: String(ui.directorSongStyle || ''),
    directorSongLyrics: String(ui.directorSongLyrics || ''),
    directorSongDuration: Number(ui.directorSongDuration || analysis?.duration || 120),
    shortFilmCharacters: Array.isArray(ui.shortFilmCharacters)
      ? ui.shortFilmCharacters as ShortFilmCharacter[]
      : Array.isArray(params.characters) ? params.characters as ShortFilmCharacter[] : [],
    shortFilmTargetDuration: Number(ui.shortFilmTargetDuration || params.target_duration || 30),
    shortFilmNarrative: ui.shortFilmNarrative == null
      ? Boolean(params.narrative_mode) : Boolean(ui.shortFilmNarrative),
    directorLoading: false,
    directorLoadingMessage: null,
    directorError: null,
  }
}

function _directorStepForPipelineStatus(
  status: api.PipelineStatus,
  fallback: AppState['directorStep'],
): AppState['directorStep'] {
  if (status.status === 'paused') {
    if (status.pause_reason === 'review_prompts') return 'review'
    if (status.pause_reason === 'review_images') return 'review_video'
  }
  if (status.status === 'completed') return 'review_video'
  if (status.phase === 'planning' || status.phase === 'resuming' || status.phase === 'polishing_prompts') {
    return 'plan'
  }
  if (status.phase === 'generating_images') return 'generate_images'
  if (
    status.phase === 'preparing_video'
    || status.phase === 'generating_video'
    || status.phase === 'post_processing'
  ) return 'review_video'
  return fallback
}

// ── Per-sub-mode working sets (Studio Video) ─────────────────────────
// Frames, Multi-Shot, Extend, and Blend each keep their OWN prompt,
// input tiles, and settings. Switching the ModeToggle stashes the
// outgoing sub-mode's full working set and restores the incoming one —
// so a Frames setup with a dozen injected keyframes survives a
// round-trip through Extend untouched. First visit to a sub-mode keeps
// the generic settings (steps, resolution, ...) but blanks the input
// spec, so Extend starts clean instead of inheriting Frames' inputs.
// In-memory only: after a reload the active sub-mode is restored (via
// savedParamsPerMode) and the others start blank again.
interface VideoSubModeStash {
  params: GenerateParams
  startImage: File | null
  endImage: File | null
  continueVideo: File | null
  continueVideoPath: string
  continueVideoUrl: string
  continueVideoDuration: number
  audioGuideFilename: string | null
  imageRefs: File[]
  imageRefType: string
  removeBackgroundRefs: boolean
  durationSeconds: number
  slidingWindowSeconds: number
  slidingWindowOverlap: number
  clips: MultiClip[]
  singlePromptMode: boolean
}

/** Temporary live state used by Studio Titles while it borrows the normal
 *  video Advanced controls. The ordinary video context is restored as a
 *  single snapshot when Titles closes. Title draft persistence belongs to
 *  the title composer; this object only protects the current video session. */
interface TitleGenerationContext {
  workflow: StudioVideoWorkflow
  generationMode: GenerationMode
  params: GenerateParams
  selectedModelPerMode: Partial<Record<GenerationMode, string>>
  savedLoraPerMode: Partial<Record<GenerationMode, LoraModeBlob>>
  savedParamsPerMode: Partial<Record<GenerationMode, SavedModeParams>>
  savedPromptPerMode: Partial<Record<string, string>>
  studioVideoCreateRoute: StudioVideoCreateRoute
  studioVideoEffectiveCreateRoute: StudioVideoEffectiveCreateRoute
  studioVideoModelPerCreateRoute: Partial<Record<StudioVideoEffectiveCreateRoute, string>>
  studioVideoRouteNotice: {
    message: string
    previousRoute: StudioVideoEffectiveCreateRoute
    previousModel: string
    undoable?: boolean
  } | null
  videoSubModeStash: Partial<Record<number, VideoSubModeStash>>
  modelOptions: ModelOptions | null
  modelOptionsLoading: boolean
  modelsLoadError: string | null
  loraWeights: Record<string, number[]>
  availableLoras: string[]
  lorasLoading: boolean
  resolutionPreset: ResolutionPreset
  aspectRatio: AspectRatio
  durationSeconds: number
  slidingWindowSeconds: number
  slidingWindowOverlap: number
  slidingWindowLocked: boolean
  restoredWindowSelectionKey: string | null
  h3WindowPlan: H3WindowPlan | null
  h3WindowOverrides: Record<string, number>
  promptEnhanceError: string | null
  startImage: File | null
  endImage: File | null
  continueVideo: File | null
  continueVideoPath: string
  continueVideoUrl: string
  continueVideoDuration: number
  audioGuideFilename: string | null
  imageRefs: File[]
  imageRefType: string
  removeBackgroundRefs: boolean
  guideVideoFps: number | null
  clips: MultiClip[]
  singlePromptMode: boolean
  spatialUpsampling: string
  filmGrainIntensity: number
  filmGrainSaturation: number
  voiceCloneEnabled: boolean
  voiceCloneMode: 'single' | 'two'
  voiceCloneRefs: { filename: string; path: string }[]
  outputCount: number
  inferenceStepsPerModel: Record<string, number>
  kreaIdentitySettingsPerModel: Record<string, KreaIdentitySettings>
  h3OptimizationPreferences: AppState['h3OptimizationPreferences']
}

type TitleGenerationParams = Partial<GenerateParams> & {
  spatial_upsampling?: string
  film_grain_intensity?: number
  film_grain_saturation?: number
}

const captureVideoSubModeStash = (s: AppState): VideoSubModeStash => ({
  params: { ...s.params },
  startImage: s.startImage,
  endImage: s.endImage,
  continueVideo: s.continueVideo,
  continueVideoPath: s.continueVideoPath,
  continueVideoUrl: s.continueVideoUrl,
  continueVideoDuration: s.continueVideoDuration,
  audioGuideFilename: s.audioGuideFilename,
  imageRefs: s.imageRefs,
  imageRefType: s.imageRefType,
  removeBackgroundRefs: s.removeBackgroundRefs,
  durationSeconds: s.durationSeconds,
  slidingWindowSeconds: s.slidingWindowSeconds,
  slidingWindowOverlap: s.slidingWindowOverlap,
  clips: s.clips,
  singlePromptMode: s.singlePromptMode,
})

function _titleModelTypeFromSettings(settings: unknown): string | undefined {
  const model = _record(_record(settings).model)
  const value = model.modelType ?? model.model_type
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

function _titleParamsHydrationSignature(params: TitleGenerationParams): string | null {
  const ancestors = new WeakSet<object>()
  const normalize = (value: unknown): unknown => {
    if (!value || typeof value !== 'object') return value
    if (ancestors.has(value)) return '[Circular]'
    ancestors.add(value)
    const normalized = Array.isArray(value)
      ? value.map(normalize)
      : Object.fromEntries(Object.entries(value as Record<string, unknown>)
          .sort(([left], [right]) => left.localeCompare(right))
          .map(([key, child]) => [key, normalize(child)]))
    ancestors.delete(value)
    return normalized
  }
  try { return JSON.stringify(normalize(params)) ?? null }
  catch { return null }
}

function _cloneLoraModeBlob(blob: LoraModeBlob): LoraModeBlob {
  return {
    activated_loras: [...(blob.activated_loras || [])],
    loras_multipliers: blob.loras_multipliers || '',
    loraWeights: Object.fromEntries(Object.entries(blob.loraWeights || {}).map(([name, weights]) => [name, [...weights]])),
    availableLoras: [...(blob.availableLoras || [])],
  }
}

function _snapshotTitleGenerationContext(state: AppState): TitleGenerationContext {
  const returnModelType = state.selectedModelPerMode.video || state.params.model_type
  const returnModel = state.models.find(model => model.model_type === returnModelType)
  const persistedWorkflow = state.savedParamsPerMode.video?._studio_video_workflow
  const returnWorkflow = state.studioVideoWorkflow === 'titles'
    ? (_normalizeStudioVideoWorkflow(persistedWorkflow, returnModel)
      ?? 'frames')
    : state.studioVideoWorkflow
  const params = {
    ...state.params,
    activated_loras: [...(state.params.activated_loras || [])],
    image_refs: Array.isArray(state.params.image_refs) ? [...state.params.image_refs] : state.params.image_refs,
    custom_settings: state.params.custom_settings ? { ...state.params.custom_settings } : undefined,
  }
  if (state.studioVideoWorkflow === 'titles') {
    const savedImageMode = state.savedParamsPerMode.video?.image_mode
    params._studio_video_workflow = returnWorkflow
    params.image_mode = typeof savedImageMode === 'number'
      ? savedImageMode
      : returnWorkflow === 'extend' ? 3 : returnWorkflow === 'blend' ? 4 : 0
  }
  const savedLoraPerMode = Object.fromEntries(
    Object.entries(state.savedLoraPerMode).map(([mode, blob]) => [mode, blob ? _cloneLoraModeBlob(blob) : blob]),
  ) as AppState['savedLoraPerMode']
  const savedParamsPerMode = Object.fromEntries(
    Object.entries(state.savedParamsPerMode).map(([mode, saved]) => [mode, saved ? { ...saved } : saved]),
  ) as AppState['savedParamsPerMode']
  const videoSubModeStash = Object.fromEntries(
    Object.entries(state.videoSubModeStash).map(([mode, saved]) => [mode, saved ? {
      ...saved,
      params: { ...saved.params },
      imageRefs: [...saved.imageRefs],
      clips: saved.clips.map(clip => ({ ...clip })),
    } : saved]),
  ) as AppState['videoSubModeStash']
  return {
    workflow: returnWorkflow,
    generationMode: state.generationMode,
    params,
    selectedModelPerMode: { ...state.selectedModelPerMode },
    savedLoraPerMode,
    savedParamsPerMode,
    savedPromptPerMode: { ...state.savedPromptPerMode },
    studioVideoCreateRoute: state.studioVideoCreateRoute,
    studioVideoEffectiveCreateRoute: state.studioVideoEffectiveCreateRoute,
    studioVideoModelPerCreateRoute: { ...state.studioVideoModelPerCreateRoute },
    studioVideoRouteNotice: state.studioVideoRouteNotice ? { ...state.studioVideoRouteNotice } : null,
    videoSubModeStash,
    modelOptions: state.modelOptions,
    modelOptionsLoading: state.modelOptionsLoading,
    modelsLoadError: state.modelsLoadError,
    loraWeights: Object.fromEntries(Object.entries(state.loraWeights).map(([name, weights]) => [name, [...weights]])),
    availableLoras: [...state.availableLoras],
    lorasLoading: state.lorasLoading,
    resolutionPreset: state.resolutionPreset,
    aspectRatio: state.aspectRatio,
    durationSeconds: state.durationSeconds,
    slidingWindowSeconds: state.slidingWindowSeconds,
    slidingWindowOverlap: state.slidingWindowOverlap,
    slidingWindowLocked: state.slidingWindowLocked,
    restoredWindowSelectionKey: state.restoredWindowSelectionKey,
    h3WindowPlan: state.h3WindowPlan,
    h3WindowOverrides: { ...state.h3WindowOverrides },
    promptEnhanceError: state.promptEnhanceError,
    startImage: state.startImage,
    endImage: state.endImage,
    continueVideo: state.continueVideo,
    continueVideoPath: state.continueVideoPath,
    continueVideoUrl: state.continueVideoUrl,
    continueVideoDuration: state.continueVideoDuration,
    audioGuideFilename: state.audioGuideFilename,
    imageRefs: [...state.imageRefs],
    imageRefType: state.imageRefType,
    removeBackgroundRefs: state.removeBackgroundRefs,
    guideVideoFps: state.guideVideoFps,
    clips: state.clips.map(clip => ({ ...clip })),
    singlePromptMode: state.singlePromptMode,
    spatialUpsampling: state.spatialUpsampling,
    filmGrainIntensity: state.filmGrainIntensity,
    filmGrainSaturation: state.filmGrainSaturation,
    voiceCloneEnabled: state.voiceCloneEnabled,
    voiceCloneMode: state.voiceCloneMode,
    voiceCloneRefs: state.voiceCloneRefs.map(reference => ({ ...reference })),
    outputCount: state.outputCount,
    inferenceStepsPerModel: { ...state.inferenceStepsPerModel },
    kreaIdentitySettingsPerModel: Object.fromEntries(
      Object.entries(state.kreaIdentitySettingsPerModel).map(([model, settings]) => [model, { ...settings }]),
    ),
    h3OptimizationPreferences: { ...state.h3OptimizationPreferences },
  }
}

function _titleLoraWeightsFromParams(params: Partial<GenerateParams>): Record<string, number[]> {
  const weights: Record<string, number[]> = {}
  const loras = params.activated_loras || []
  const multipliers = String(params.loras_multipliers || '').split(' ').filter(Boolean)
  for (let index = 0; index < loras.length; index++) {
    weights[loras[index]] = (multipliers[index] || '1.00').split(';').map(Number)
  }
  return weights
}

// The "input spec" — everything the Inputs panel + prompt box write into
// params. Blanked when entering a sub-mode with no stash yet; the
// generic generation settings (steps, resolution, guidance, ...) carry
// over and only diverge per-sub-mode once the user changes them there.
const BLANK_VIDEO_INPUT_PARAMS: Partial<GenerateParams> = {
  prompt: '',
  image_start: undefined,
  image_end: undefined,
  image_refs: undefined,
  frames_positions: undefined,
  injection_strength: undefined,
  video_prompt_type: '',
  image_prompt_type: '',
  audio_prompt_type: '',
  audio_guide: undefined,
  video_guide: undefined,
  video_mask: undefined,
  minimax_h3_control_visual_mode: 'prompt',
  video_source: undefined,
  input_video_strength: undefined,
}

const resolutionMap: Partial<Record<ResolutionPreset, Record<AspectRatio, string>>> = {
  'auto': {
    'auto': 'auto',
    '21:9': 'auto',
    '16:9': 'auto',
    '9:16': 'auto',
    '1:1': 'auto',
    '4:3': 'auto',
    '3:4': 'auto',
  },
  '480p': {
    'auto': 'auto_480p',
    '21:9': '1120x480',
    '16:9': '848x480',
    '9:16': '480x848',
    '1:1': '672x672',
    '4:3': '736x544',
    '3:4': '544x736',
  },
  '540p': {
    'auto': 'auto_540p',
    '21:9': '1280x544',
    '16:9': '960x544',
    '9:16': '544x960',
    '1:1': '736x736',
    '4:3': '832x608',
    '3:4': '608x832',
  },
  '720p': {
    'auto': 'auto_720p',
    // Shared ultrawide canvas for images and H3, aligned to 32 pixels.
    '21:9': '1632x704',
    '16:9': '1280x720',
    '9:16': '720x1280',
    '1:1': '1024x1024',
    '4:3': '1104x832',
    '3:4': '832x1104',
  },
  '768p': {
    'auto': 'auto_768p',
    '21:9': '1792x768',
    '16:9': '1344x768',
    '9:16': '768x1344',
    '1:1': '768x768',
    '4:3': '1024x768',
    '3:4': '768x1024',
  },
  '1080p': {
    'auto': 'auto_1080p',
    '21:9': '2528x1088',
    '16:9': '1920x1088',
    '9:16': '1088x1920',
    '1:1': '1024x1024',
    '4:3': '1920x1088',
    '3:4': '1088x1920',
  },
}

export function resolveResolution(
  modelOptions: ModelOptions | null,
  preset: ResolutionPreset,
  ratio: AspectRatio,
): string {
  const modelValues = modelOptions?.resolution_presets?.[preset]?.values
  return modelValues?.[ratio]
    || modelValues?.['16:9']
    || resolutionMap[preset]?.[ratio]
    || resolutionMap[preset]?.['16:9']
    || '1280x720'
}

function findResolutionSelection(
  resolution: string,
  modelOptions: ModelOptions | null,
): { preset: ResolutionPreset; ratio: AspectRatio } | null {
  const maps: Array<Partial<Record<ResolutionPreset, { values: Partial<Record<AspectRatio, string>> }>>> = []
  if (modelOptions?.resolution_presets) maps.push(modelOptions.resolution_presets)
  maps.push(Object.fromEntries(
    Object.entries(resolutionMap).map(([preset, values]) => [preset, { values }]),
  ) as Partial<Record<ResolutionPreset, { values: Partial<Record<AspectRatio, string>> }>>)

  for (const presetMap of maps) {
    for (const [preset, config] of Object.entries(presetMap)) {
      for (const [ratio, value] of Object.entries(config?.values || {})) {
        if (value === resolution) {
          return {
            preset: preset as ResolutionPreset,
            ratio: ratio as AspectRatio,
          }
        }
      }
    }
  }
  return null
}

let _galleryRevision = 0
let _galleryMetadataRevision = 0
let _galleryMorePending = false
let _galleryRefreshRequest = 0
let _galleryRefreshApplied = 0
const _directorGalleryRequestTokens = new Map<string, number>()

function galleryQuery(state: AppState) {
  return {
    workspace: state.browsingAllFolders ? '__all__' : state.browsingUploads ? '__uploads__' : state.activeWorkspace,
    mediaFilter: state.mediaFilter,
    search: state.outputSearchQuery.trim() || undefined,
    // This option is only used by the gallery store. Editor asset discovery
    // calls fetchOutputs directly and keeps the backend's default behavior.
    groupDirectorClips: true,
  }
}

// Memoization cache for filteredOutputs — ensures stable references
let _foCachedOutputs: OutputFile[] = []
let _foCachedFilter: MediaFilter = 'all'
let _foCachedResult: OutputFile[] = []
let _foCachedDirectorGroups: DirectorGalleryGroups | null = null
let _foCachedFlattenedInput: OutputFile[] | null = null
let _foCachedFlattenedResult: OutputFile[] = []

function computeFilteredOutputs(outputs: OutputFile[], mediaFilter: MediaFilter): OutputFile[] {
  if (outputs === _foCachedOutputs && mediaFilter === _foCachedFilter) {
    return _foCachedResult
  }
  _foCachedOutputs = outputs
  _foCachedFilter = mediaFilter
  if (mediaFilter === 'all') {
    _foCachedResult = outputs
  } else if (mediaFilter === 'videos') {
    _foCachedResult = outputs.filter(o => o.type === 'video')
  } else if (mediaFilter === 'images') {
    _foCachedResult = outputs.filter(o => o.type === 'image')
  } else if (mediaFilter === 'audio') {
    _foCachedResult = outputs.filter(o => o.type === 'audio')
  } else if (mediaFilter === 'avatars') {
    // "Edits" filter — show outputs from any of the Edit tab sub-modes.
    // Filter by `edit_sub_mode` (set by retake/inpaint/outpaint/restyle/
    // edit_anything endpoints) rather than `mode === 'avatar'`, because
    // those endpoints write `mode: 'video'` for backwards compatibility
    // and the old check produced an empty list. Falls back to mode check
    // for any legacy outputs that predate the edit_sub_mode tagging.
    _foCachedResult = outputs.filter(o => !!o.edit_sub_mode || o.mode === 'avatar')
  } else if (mediaFilter === 'multiclip') {
    // Backend already filters to multiclip + sliding window finals — pass through
    _foCachedResult = outputs
  } else if (mediaFilter === 'favorites') {
    _foCachedResult = outputs.filter(o => o.favorite)
  } else {
    _foCachedResult = outputs
  }
  return _foCachedResult
}

function computeDirectorGalleryOutputs(outputs: OutputFile[], groups: DirectorGalleryGroups): OutputFile[] {
  if (outputs === _foCachedFlattenedInput && groups === _foCachedDirectorGroups) {
    return _foCachedFlattenedResult
  }
  _foCachedFlattenedInput = outputs
  _foCachedDirectorGroups = groups
  _foCachedFlattenedResult = flattenDirectorGalleryOutputs(outputs, groups)
  return _foCachedFlattenedResult
}

function preserveGallerySelection(
  get: () => AppState,
  selectedId: string | null,
  fallbackId?: string | null,
): void {
  const state = get()
  const rows = state.filteredOutputs()
  let nextIndex = selectedId
    ? rows.findIndex(output => outputIdentity(output) === selectedId)
    : -1
  if (nextIndex < 0 && fallbackId) {
    nextIndex = rows.findIndex(output => outputIdentity(output) === fallbackId)
  }
  if (nextIndex < 0 && rows.length > 0) {
    nextIndex = Math.min(state.selectedOutput, rows.length - 1)
  }
  if (nextIndex < 0) {
    ++_galleryMetadataRevision
    get().setSelectedOutput(0)
    return
  }
  const nextId = outputIdentity(rows[nextIndex])
  if (state.selectedOutput !== nextIndex || selectedId !== nextId) state.setSelectedOutput(nextIndex)
}

/** Use the selected video model even when Studio last loaded an audio model. */
async function _directorTimelineOptions(state: AppState): Promise<api.DirectorTimelineOptions> {
  const videoModel = state.selectedModelPerMode.video || DEFAULT_DIRECTOR_VIDEO_MODEL
  const options = await api.fetchModelOptions(videoModel)
  return {
    video_model: videoModel,
    image_model: state.selectedModelPerMode.image || 'flux2_klein_9b',
    audio_path: state.directorAudioPath || undefined,
    director_max_shot_frames: state.directorVideoMaxShotFramesByModel[videoModel],
    ...(state.directorSkill === 'music_video' && !state.directorSeamless
      ? {director_music_clip_seconds: state.directorMusicClipSeconds} : {}),
    director_resolution_preset: state.directorResolution,
    director_aspect_ratio: state.directorAspectRatio,
    video_params: { resolution: resolveResolution(options, state.directorResolution, state.directorAspectRatio) },
  }
}

/** Resolve whether the current Director selection owns generated per-shot
 *  images. This mirrors services/director_video_strategy.py so the manual
 *  browser flow and the durable server pipeline take the same branch. */
function _directorUsesGeneratedShotImages(state: AppState): boolean {
  const videoModel = state.selectedModelPerMode.video || DEFAULT_DIRECTOR_VIDEO_MODEL
  const selectedModel = state.models.find(
    model => model.model_type === videoModel,
  )
  const support = selectedModel?.director?.shot_image_support
  const guidance = state.directorShotImageGuidance
  if (guidance === 'prompt_only') return false
  if (guidance === 'generate') return true
  if (!support || support === 'required') return true
  if (support === 'direct_references') return false
  return Boolean(
    state.directorReferenceImage
    || state.directorReferenceImagePath
    || state.directorCharacterRefs.length
    || state.directorCharacterRefPaths.length
    || state.directorLocationRefs.length
    || state.directorLocationRefPaths.length
    || (
      selectedModel?.director?.video_strategy === 'omni_reference'
      && state.directorH3References.some(
        reference => reference.type === 'image' || reference.type === 'video',
      )
    )
  )
}

function _isOmniVideoModel(model: ModelDef | undefined): boolean {
  return Boolean(
    model?.omni_reference
    || model?.director?.video_strategy === 'omni_reference'
    || model?.model_type.toLowerCase().startsWith('minimax_h3_ref2va'),
  )
}

function _isStudioLtxVideoModel(model: ModelDef | undefined): boolean {
  const family = String(model?.family || '').toLowerCase()
  const architecture = String(model?.architecture || '').toLowerCase()
  return family === 'ltx2' || family === 'ltx25' || architecture.startsWith('ltx2')
}

function _isH3FirstLastVideoModel(model: ModelDef | undefined): boolean {
  const architecture = String(model?.architecture || '').toLowerCase()
  return architecture.startsWith('minimax_h3') && !_isOmniVideoModel(model)
}

export interface StudioVideoMediaIntent {
  workflow: 'frames' | 'references' | 'avatar'
  hasFrameGuidance: boolean
  hasOmniReferences: boolean
  hasAudioDrive: boolean
}

export function hasLongCatAvatarAnchorImage(
  state: Pick<AppState, 'startImage' | 'params' | 'imageRefs' | 'imageRefType' | 'modelOptions'>,
): boolean {
  const startPaths = Array.isArray(state.params.image_start)
    ? state.params.image_start : [state.params.image_start]
  if (state.startImage || startPaths.some(path => typeof path === 'string' && path.trim())) return true

  const referencePromptType = String(state.params.video_prompt_type || '')
  if (referencePromptType.includes('F') || String(state.params.frames_positions || '').trim()) return false

  const referenceChoices = state.modelOptions?.image_ref_choices?.choices ?? []
  const effectiveImageRefType = state.imageRefType || (
    referenceChoices.some(([, value]) => value.includes('K'))
      ? 'KI'
      : referenceChoices.some(([, value]) => value === 'I')
        ? 'I'
        : referenceChoices[0]?.[1] || ''
  )
  if (state.imageRefs.length > 0 && effectiveImageRefType.includes('I')) return true

  return Array.isArray(state.params.image_refs)
    && state.params.image_refs.some(path => typeof path === 'string' && path.trim())
    && String(state.params.video_prompt_type || '').includes('I')
    && !String(state.params.video_prompt_type || '').includes('F')
    && !String(state.params.frames_positions || '').trim()
}

/** Shared by the visible Generate button and queued/shortcut submissions. */
export function studioAvatarInputError(
  state: Pick<AppState, 'models' | 'params' | 'startImage' | 'imageRefs' | 'imageRefType' | 'modelOptions'>,
): string | null {
  const model = state.models.find(item => item.model_type === state.params.model_type)
  if (!isLongCatAvatarModel(model)) return 'Enable or select a LongCat Avatar model.'
  const missing = [
    !hasLongCatAvatarAnchorImage(state) ? 'an anchor image' : null,
    !state.params.audio_guide ? 'Voice audio 1' : null,
    isMultiSpeakerAvatarModel(model) && !state.params.audio_guide2 ? 'Voice audio 2' : null,
  ].filter(Boolean)
  if (missing.length) return `Avatar needs ${missing.join(' and ')} before generation.`
  if (isMultiSpeakerAvatarModel(model)
    && !parseAvatarSpeakerRegions(state.params.speakers_locations ?? DEFAULT_AVATAR_SPEAKER_LOCATIONS)) {
    return 'Choose two valid speaker regions with Left < Right and Top < Bottom.'
  }
  return null
}

/**
 * Studio Frames exposes regular T2V/I2V engines while filtering them against
 * the attached fixed-frame and audio roles. LTX/H3 need architecture fallbacks
 * because some upstream definitions do not populate the legacy flags. Studio
 * References is a separate contract and exposes only H3 Omni.
 */
export function modelSupportsStudioVideoMediaIntent(
  model: ModelDef | undefined,
  intent: StudioVideoMediaIntent,
): boolean {
  if (!model) return false
  const isOmni = _isOmniVideoModel(model)
  const isLtx = _isStudioLtxVideoModel(model)
  const isFirstLast = _isH3FirstLastVideoModel(model)
  if (intent.workflow === 'avatar') {
    // Selection exposes the required inputs before any media has been uploaded.
    return isLongCatAvatarModel(model) && model.is_i2v && model.supports_audio_input === true
  }
  if (isLongCatAvatarModel(model)) return false
  const supportsTextGeneration = model.is_t2v || isLtx || isFirstLast
  const supportsFrameGeneration = model.is_i2v || isLtx || isFirstLast
  if (!isOmni && !supportsTextGeneration && !supportsFrameGeneration) return false

  // Frames and References are intentionally separate conditioning
  // contracts. References exposes only H3 Omni. Frames exposes LTX and H3
  // First / Last and never lets a hidden reference manifest switch engines.
  if (intent.workflow === 'references') return isOmni
  if (isOmni) return false

  if (intent.hasOmniReferences) return false
  if (intent.hasFrameGuidance && intent.hasAudioDrive) {
    return supportsFrameGeneration && model.supports_audio_input === true
  }
  if (intent.hasFrameGuidance) return supportsFrameGeneration
  if (intent.hasAudioDrive) {
    return (supportsTextGeneration || supportsFrameGeneration) && model.supports_audio_input === true
  }
  // With no media attached, show both T2V and I2V choices. Selecting an
  // I2V-only model leaves Generate disabled until the user adds a frame.
  return supportsTextGeneration || supportsFrameGeneration
}

function _pairedH3CreateModel(
  modelType: string,
  route: StudioVideoEffectiveCreateRoute,
  models: ModelDef[],
): string | null {
  const companion = models.find(model => model.model_type === modelType)?.h3_companion_models
  if (companion) return (route === 'omni' ? companion.references : companion.frames) || null
  const pairs: Record<string, { firstLast: string; omni: string }> = {
    minimax_h3: { firstLast: 'minimax_h3', omni: 'minimax_h3_ref2va' },
    minimax_h3_ref2va: { firstLast: 'minimax_h3', omni: 'minimax_h3_ref2va' },
    minimax_h3_full: { firstLast: 'minimax_h3_full', omni: 'minimax_h3_ref2va_full' },
    minimax_h3_ref2va_full: { firstLast: 'minimax_h3_full', omni: 'minimax_h3_ref2va_full' },
    minimax_h3_fused_turbo: { firstLast: 'minimax_h3_fused_turbo', omni: 'minimax_h3_ref2va_fused_turbo' },
    minimax_h3_ref2va_fused_turbo: { firstLast: 'minimax_h3_fused_turbo', omni: 'minimax_h3_ref2va_fused_turbo' },
    minimax_h3_singularity: { firstLast: 'minimax_h3_singularity', omni: 'minimax_h3_ref2va_singularity' },
    minimax_h3_ref2va_singularity: { firstLast: 'minimax_h3_singularity', omni: 'minimax_h3_ref2va_singularity' },
    minimax_h3_dasiwa: { firstLast: 'minimax_h3_dasiwa', omni: 'minimax_h3_ref2va_dasiwa' },
    minimax_h3_ref2va_dasiwa: { firstLast: 'minimax_h3_dasiwa', omni: 'minimax_h3_ref2va_dasiwa' },
    minimax_h3_dasiwa_turbo: { firstLast: 'minimax_h3_dasiwa_turbo', omni: 'minimax_h3_ref2va_dasiwa_turbo' },
    minimax_h3_ref2va_dasiwa_turbo: { firstLast: 'minimax_h3_dasiwa_turbo', omni: 'minimax_h3_ref2va_dasiwa_turbo' },
  }
  const pair = pairs[modelType]
  if (!pair) return null
  return route === 'omni' ? pair.omni : pair.firstLast
}

function _resolveStudioCreateModel(
  state: AppState,
  inputState: StudioVideoMediaIntent & { desired: StudioVideoEffectiveCreateRoute },
): string {
  const route = inputState.desired
  const enabledModels = enabledModelsForContext(state, `video:${inputState.workflow}`)
  const isAvailable = (model: ModelDef | undefined) => Boolean(model
    && enabledModels.has(model.model_type) && (!model.nsfw_only || state.servicesConfig?.nsfw_mode))
  const currentType = String(state.params.model_type || state.selectedModelPerMode.video || '')
  const current = state.models.find(model => model.model_type === currentType)
  if (isAvailable(current) && modelSupportsStudioVideoMediaIntent(current, inputState)) return currentType

  const rememberedType = state.studioVideoModelPerCreateRoute[route]
  const remembered = state.models.find(model => model.model_type === rememberedType)
  if (
    rememberedType
    && isAvailable(remembered)
    && modelSupportsStudioVideoMediaIntent(remembered, inputState)
  ) return rememberedType

  const pairedType = _pairedH3CreateModel(currentType, route, state.models)
  const paired = state.models.find(model => model.model_type === pairedType)
  if (
    pairedType
    && isAvailable(paired)
    && modelSupportsStudioVideoMediaIntent(paired, inputState)
  ) return pairedType

  const candidates = state.models.filter(model => (
    isAvailable(model)
    && modelSupportsStudioVideoMediaIntent(model, inputState)
  ))
  if (route === 'omni') {
    const prunedH3 = candidates.find(model => model.model_type === 'minimax_h3_ref2va')
    if (prunedH3) return prunedH3.model_type
  }
  return candidates[0]?.model_type || currentType
}

function _studioCreateInputState(state: AppState): {
  desired: StudioVideoEffectiveCreateRoute
  conflict: boolean
} & StudioVideoMediaIntent {
  const workflow = state.studioVideoWorkflow === 'references' ? 'references'
    : state.studioVideoWorkflow === 'avatar' ? 'avatar' : 'frames'
  const references = state.params.minimax_h3_references ?? []
  // An exact music/performance timeline is accepted by LTX or H3 Omni.
  // Every identity/scene/motion/voice/style reference is native Ref2VA intent.
  const hasOmniReferences = workflow === 'references' && references.some(reference => !(
    reference.type === 'audio' && reference.audio_intent === 'drive'
  ))
  const hasAudioDrive = Boolean(
    workflow !== 'references'
      ? state.params.audio_guide
      : references.some(reference => (
        (reference.type === 'audio' && reference.audio_intent === 'drive')
        || (reference.type === 'video' && _videoAudioRole(reference) === 'drive')
      ))
  )
  const hasFrameGuidance = workflow === 'avatar' ? hasLongCatAvatarAnchorImage(state) : workflow === 'frames' && Boolean(
    state.startImage
    || state.endImage
    || state.params.image_start
    || state.params.image_end
    || state.imageRefs.length
    || (
      Array.isArray(state.params.image_refs)
      && state.params.image_refs.length
      && state.params.frames_positions
    )
  )
  return {
    workflow,
    desired: workflow === 'avatar' ? 'avatar' : workflow === 'references'
      ? 'omni'
      : hasFrameGuidance
        ? 'guided'
        : hasAudioDrive
          ? 'audio'
          : 'generate',
    conflict: false,
    hasFrameGuidance,
    hasOmniReferences,
    hasAudioDrive,
  }
}

type StudioSourceAudioTranscriptState = {
  generationMode: GenerationMode
  studioVideoWorkflow: StudioVideoWorkflow
  params: Pick<GenerateParams,
    'image_mode' | 'audio_prompt_type' | 'audio_guide' | 'audio_frame_offset' | 'minimax_h3_references'
    | 'source_audio_transcript_in_prompt' | 'source_audio_transcript_for_enhancement'>
}

/** True only when Frames/References has an exact source soundtrack driver. */
export function hasStudioSourceAudioTranscriptDriver(state: StudioSourceAudioTranscriptState): boolean {
  if (state.generationMode !== 'video' || Number(state.params.image_mode) !== 0) return false
  if (state.studioVideoWorkflow === 'frames') {
    const audioMode = String(state.params.audio_prompt_type || '').replace(/[NV]/g, '')
    return Boolean(state.params.audio_guide) && audioMode.includes('A')
  }
  if (state.studioVideoWorkflow !== 'references') return false
  return (state.params.minimax_h3_references ?? []).some(reference => (
    (reference.type === 'audio' && reference.audio_intent === 'drive')
    || (reference.type === 'video' && _videoAudioRole(reference) === 'drive')
  ))
}

function _sourceAudioTranscriptRequestParams(state: StudioSourceAudioTranscriptState): Pick<GenerateParams,
  'source_audio_transcript_in_prompt' | 'source_audio_transcript_for_enhancement' | 'audio_frame_offset'> {
  if (!hasStudioSourceAudioTranscriptDriver(state)) return {}
  return {
    source_audio_transcript_in_prompt: state.params.source_audio_transcript_in_prompt === true,
    source_audio_transcript_for_enhancement: state.params.source_audio_transcript_for_enhancement === true,
    audio_frame_offset: state.params.audio_frame_offset,
  }
}

function _sourceAudioTranscriptGuide(state: StudioSourceAudioTranscriptState): string | undefined {
  return hasStudioSourceAudioTranscriptDriver(state) && state.studioVideoWorkflow === 'frames'
    ? state.params.audio_guide || undefined
    : undefined
}

function _audioSubModeForModel(modelType: string): import('../types').AudioSubMode {
  if (sfxModelTypes.has(modelType)) return 'sfx'
  if (isMusicModelType(modelType)) return 'music'
  return 'speech'
}

export function canEnhanceOnGeneration(state: Pick<AppState, 'generationMode' | 'studioVideoWorkflow' | 'studioImageWorkflow'>): boolean {
  return (state.generationMode === 'video' && ['frames', 'references', 'avatar'].includes(state.studioVideoWorkflow))
    || (state.generationMode === 'image' && ['generate', 'image_edit'].includes(state.studioImageWorkflow))
}

/** Explicit choices apply once. The saved default never rewrites a completed draft. */
export function shouldEnhanceOnGeneration(state: Pick<AppState,
  'generationMode' | 'studioVideoWorkflow' | 'studioImageWorkflow' | 'enhanceOnGeneration'
  | 'enhanceOnGenerationDefault' | 'params' | 'h3WindowPlan'>): boolean {
  if (!canEnhanceOnGeneration(state)) return false
  if (state.enhanceOnGeneration !== null) return state.enhanceOnGeneration
  if (state.generationMode === 'image' && state.studioImageWorkflow === 'image_edit') return false
  const draft = state.params._prompt_enhancement
  const hasEnhancedPrompt = draft?.state === 'complete' && draft.enhanced_prompt === state.params.prompt
  const hasEnhancedWindows = state.h3WindowPlan?.source_prompt === state.params.prompt
    && state.h3WindowPlan.planned_by !== 'manual' && state.h3WindowPlan.windows.length > 0
  return state.enhanceOnGenerationDefault && !hasEnhancedPrompt && !hasEnhancedWindows
}

/** Persist navigation/model choices, step counts, Krea identity, enhancement and H3 acceleration preferences.
 *  This deliberately does not restore project state, prompts, uploads,
 *  seeds, LoRAs, or other Advanced controls. The server mirror makes the
 *  choices survive Pinokio assigning a different browser origin/port. */
function _persistStickyStudioPreferences(state: AppState) {
  const titleContext = state.titleGenerationContext
  const selectedModelPerMode = titleContext?.selectedModelPerMode ?? state.selectedModelPerMode
  const savedParamsPerMode = titleContext?.savedParamsPerMode ?? state.savedParamsPerMode
  const savedLoraPerMode = titleContext?.savedLoraPerMode ?? state.savedLoraPerMode
  const savedPromptPerMode = titleContext?.savedPromptPerMode ?? state.savedPromptPerMode
  const inferenceStepsPerModel = titleContext?.inferenceStepsPerModel ?? state.inferenceStepsPerModel
  const kreaIdentitySettingsPerModel = titleContext?.kreaIdentitySettingsPerModel ?? state.kreaIdentitySettingsPerModel
  const h3OptimizationPreferences = titleContext?.h3OptimizationPreferences ?? state.h3OptimizationPreferences
  const durableGenerationMode: Exclude<GenerationMode, 'tools'> = (
    state.generationMode === 'tools'
      ? state.toolsUpscaleMedia === 'image' ? 'image' : 'video'
      : state.generationMode
  )
  // Startup callbacks may save other Studio choices before preferences arrive.
  // Do not replace a saved opt-in with the store's initial false value.
  const enhancementDefault = _studioPreferencesHydrated || _enhancementDefaultChanged
    ? state.enhanceOnGenerationDefault : undefined
  const kreaIdentitySettings = _studioPreferencesHydrated
    ? kreaIdentitySettingsPerModel : undefined
  _saveSettings({
    generationMode: durableGenerationMode,
    selectedModelPerMode,
    savedParamsPerMode,
    savedLoraPerMode,
    savedPromptPerMode,
    studioVideoWorkflow: state.studioVideoWorkflow,
    studioImageWorkflow: state.studioImageWorkflow,
    audioSubMode: state.audioSubMode,
    selectedModelPerAudioSubMode: state.selectedModelPerAudioSubMode,
    inferenceStepsPerModel,
    kreaIdentitySettingsPerModel: kreaIdentitySettings,
    enhanceOnGenerationDefault: enhancementDefault,
    h3OptimizationPreferences,
  }, state.loraIdByFilename, Boolean(titleContext))

  const update: api.StudioPreferenceUpdate = {
    generation_mode: durableGenerationMode,
    studio_video_workflow: state.studioVideoWorkflow,
    studio_image_workflow: state.studioImageWorkflow,
    audio_sub_mode: state.audioSubMode,
    selected_model_per_mode: Object.fromEntries(
      Object.entries(selectedModelPerMode).filter(([, model]) => Boolean(model)),
    ),
    selected_model_per_audio_sub_mode: Object.fromEntries(
      Object.entries(state.selectedModelPerAudioSubMode).filter(([, model]) => Boolean(model)),
    ),
    h3_optimizations: h3OptimizationPreferences,
    inference_steps_per_model: inferenceStepsPerModel,
    ...(_studioPreferencesHydrated ? { krea_identity_loras: nativeLoraStacks } : {}),
    krea_identity_settings_per_model: kreaIdentitySettings,
    enhance_on_generation_default: enhancementDefault,
    ...(_musicDefaultsVersion > 0 ? {music_defaults_version: _musicDefaultsVersion} : {}),
    ...(_studioPreferencesHydrated ? {director_music_model: state.directorMusicModel} : {}),
    ...(_studioPreferencesHydrated || _directorMusicClipChanged
      ? {director_music_clip_seconds: state.directorMusicClipSeconds} : {}),
    ...(_studioPreferencesHydrated || _directorGpuLimitsChanged
      ? {director_max_shot_frames_per_model: state.directorVideoMaxShotFramesByModel} : {}),
  }
  _studioPreferencesSaveTask = _studioPreferencesSaveTask
    .catch(() => { /* a later preference save should still run */ })
    .then(async () => {
      await api.updateStudioPreferences(update)
    })
    .catch(error => {
      console.warn('Failed to save Studio preferences:', error)
    })
}

function _rememberKreaIdentitySettings(
  storeGet: () => AppState,
  storeSet: (update: Pick<AppState, 'kreaIdentitySettingsPerModel'>) => void,
  modelType: string,
  value: unknown,
) {
  if (!isKreaIdentityEdit(modelType)) return
  const state = storeGet()
  const settings = normalizeKreaIdentitySettings(value)
  const previous = state.kreaIdentitySettingsPerModel[modelType]
  if (previous && Object.entries(settings).every(([key, setting]) => previous[key as keyof KreaIdentitySettings] === setting)) return
  _kreaIdentitySettingsChanged = true
  storeSet({ kreaIdentitySettingsPerModel: { ...state.kreaIdentitySettingsPerModel, [modelType]: settings } })
  _persistStickyStudioPreferences(storeGet())
}

function _rememberInferenceSteps(
  storeGet: () => AppState,
  storeSet: (update: Pick<AppState, 'inferenceStepsPerModel'>) => void,
  modelType: string,
  value: unknown,
) {
  if (!modelType || typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 1000) return
  const state = storeGet()
  if (state.inferenceStepsPerModel[modelType] === value) return
  if (state.modelOptions?.model_type === modelType && state.modelOptions.lock_inference_steps) return
  if (state.params.model_type === modelType && modelType.startsWith('minimax_h3') && state.params.minimax_h3_turbo_mode === true) return
  storeSet({ inferenceStepsPerModel: { ...state.inferenceStepsPerModel, [modelType]: value } })
  _persistStickyStudioPreferences(storeGet())
}

export const useStore = create<AppState>((set, get) => ({
  // Generation mode
  generationMode: 'video',
  studioVideoWorkflow: 'frames' as StudioVideoWorkflow,
  titleGenerationContext: null,
  titleGenerationContextParamsHydrationKey: null,
  enterTitleGenerationContext: (requestedModelType, requestedParams) => {
    if (get().generationMode !== 'video') get().setGenerationMode('video')
    let state = get()
    const firstEntry = !state.titleGenerationContext

    if (firstEntry && state.studioVideoWorkflow !== 'titles') {
      const previousImageMode = Number(state.params.image_mode) || 0
      set(current => ({
        videoSubModeStash: {
          ...current.videoSubModeStash,
          [previousImageMode]: captureVideoSubModeStash(current),
        },
      }))
      state = get()
    }

    const currentTitleContext = state.titleGenerationContext
    const titleSettingsModel = _titleModelTypeFromSettings(state.params._studio_title_settings)
    const requestedFromParams = typeof requestedParams?.model_type === 'string'
      ? requestedParams.model_type : undefined
    const wantedModelType = requestedModelType || requestedFromParams
      || (currentTitleContext ? state.params.model_type : titleSettingsModel || TITLE_MODEL)
    const isVideoModel = (type: string | undefined) => {
      const model = state.models.find(candidate => candidate.model_type === type)
      return !!model && getModelMode(type!, model.family) === 'video'
    }
    const modelType = isVideoModel(wantedModelType)
      ? wantedModelType
      : isVideoModel(TITLE_MODEL) ? TITLE_MODEL : state.params.model_type
    const currentModelType = String(state.params.model_type || '')
    const context = currentTitleContext || _snapshotTitleGenerationContext(state)
    const requestedParamsSignature = requestedParams
      ? _titleParamsHydrationSignature(requestedParams) : null
    const applyRequestedParams = Boolean(requestedParams)
      && (firstEntry
        || requestedParamsSignature == null
        || requestedParamsSignature !== state.titleGenerationContextParamsHydrationKey
        || modelType !== currentModelType)
    const titleParams = applyRequestedParams && requestedParams
      ? { ...requestedParams }
      : undefined
    const titleExtras = _record(titleParams)
    const titleVoicePaths = Array.isArray(titleExtras.voice_clone_refs)
      ? titleExtras.voice_clone_refs.filter((path): path is string => typeof path === 'string' && Boolean(path)).slice(0, 2)
      : []
    if (titleParams) {
      delete titleParams.model_type
      delete titleParams.image_mode
      delete titleParams._studio_video_workflow
    }

    const baseParams: GenerateParams = firstEntry
      ? {
          ...defaultParams,
          prompt: '',
          model_type: currentModelType,
          image_mode: 0,
          _studio_video_workflow: 'titles',
          _studio_title_settings: state.params._studio_title_settings,
        }
      : { ...state.params }
    const preserveDefaultsSince = { ...baseParams } as GenerateParams
    if (titleParams) {
      for (const key of Object.keys(titleParams)) {
        delete (preserveDefaultsSince as unknown as Record<string, unknown>)[key]
      }
    }
    const initialTitleParams = {
      ...baseParams,
      ...(titleParams || {}),
      model_type: modelType,
      image_mode: 0,
      _studio_video_workflow: 'titles' as const,
    }

    if (firstEntry) {
      _titleGenerationContextActive = true
      _titleGenerationContextEpoch += 1
      _modelOptionsSeq += 1
      _loraLoadSeq += 1
      set({
        titleGenerationContext: context,
        titleGenerationContextParamsHydrationKey: titleParams ? requestedParamsSignature : null,
        studioVideoWorkflow: 'titles',
        params: initialTitleParams,
        modelOptions: state.modelOptions?.model_type === modelType ? state.modelOptions : null,
        modelOptionsLoading: false,
        loraWeights: titleParams ? _titleLoraWeightsFromParams(initialTitleParams) : {},
        availableLoras: [],
        lorasLoading: false,
        startImage: null,
        endImage: null,
        continueVideo: null,
        continueVideoPath: '',
        continueVideoUrl: '',
        continueVideoDuration: 0,
        audioGuideFilename: null,
        imageRefs: [],
        imageRefType: '',
        removeBackgroundRefs: false,
        guideVideoFps: null,
        clips: [],
        singlePromptMode: false,
        resolutionPreset: '720p',
        aspectRatio: '16:9',
        durationSeconds: typeof titleExtras.duration_seconds === 'number'
          ? Number(titleExtras.duration_seconds) : 5,
        slidingWindowSeconds: 5,
        slidingWindowOverlap: 5,
        slidingWindowLocked: false,
        h3WindowPlan: null,
        promptEnhanceError: null,
        spatialUpsampling: typeof titleExtras.spatial_upsampling === 'string'
          ? titleExtras.spatial_upsampling : '',
        filmGrainIntensity: typeof titleExtras.film_grain_intensity === 'number'
          ? titleExtras.film_grain_intensity : 0,
        filmGrainSaturation: typeof titleExtras.film_grain_saturation === 'number'
          ? titleExtras.film_grain_saturation : 0.5,
        voiceCloneEnabled: titleExtras.voice_clone_enabled === true,
        voiceCloneMode: titleExtras.voice_clone_mode === 'two' ? 'two' : 'single',
        voiceCloneRefs: titleVoicePaths.map(path => ({ filename: _assetName(path, 'Voice reference'), path })),
        outputCount: typeof titleParams?.repeat_generation === 'number' ? titleParams.repeat_generation : 1,
      })
    } else if (titleParams || modelType !== currentModelType) {
      set({
        params: initialTitleParams,
        ...(titleParams
          ? { titleGenerationContextParamsHydrationKey: requestedParamsSignature } : {}),
        ...(titleParams ? {
          loraWeights: _titleLoraWeightsFromParams(initialTitleParams),
          durationSeconds: typeof titleExtras.duration_seconds === 'number' ? titleExtras.duration_seconds : 5,
          spatialUpsampling: typeof titleExtras.spatial_upsampling === 'string' ? titleExtras.spatial_upsampling : '',
          filmGrainIntensity: typeof titleExtras.film_grain_intensity === 'number' ? titleExtras.film_grain_intensity : 0,
          filmGrainSaturation: typeof titleExtras.film_grain_saturation === 'number' ? titleExtras.film_grain_saturation : 0.5,
          voiceCloneEnabled: titleExtras.voice_clone_enabled === true,
          voiceCloneMode: titleExtras.voice_clone_mode === 'two' ? 'two' : 'single',
          voiceCloneRefs: titleVoicePaths.map(path => ({ filename: _assetName(path, 'Voice reference'), path })),
          outputCount: typeof titleParams.repeat_generation === 'number' ? titleParams.repeat_generation : 1,
        } : {}),
      })
    }

    state = get()
    const selectedDuringEntry = firstEntry || modelType !== currentModelType
    if (selectedDuringEntry) {
      _titleGenerationContextEpoch += 1
      get().selectModel(modelType, titleParams ? preserveDefaultsSince : undefined)
      if (titleParams) {
        set(current => ({
          params: {
            ...current.params,
            ...titleParams,
            model_type: modelType,
            image_mode: 0,
            _studio_video_workflow: 'titles',
          },
          loraWeights: _titleLoraWeightsFromParams({ ...current.params, ...titleParams }),
          ...(typeof (titleParams as Record<string, unknown>).duration_seconds === 'number'
            ? { durationSeconds: Number((titleParams as Record<string, unknown>).duration_seconds) } : {}),
          ...(typeof (titleParams as Record<string, unknown>).spatial_upsampling === 'string'
            ? { spatialUpsampling: String((titleParams as Record<string, unknown>).spatial_upsampling) } : {}),
          ...(typeof (titleParams as Record<string, unknown>).film_grain_intensity === 'number'
            ? { filmGrainIntensity: Number((titleParams as Record<string, unknown>).film_grain_intensity) } : {}),
          ...(typeof (titleParams as Record<string, unknown>).film_grain_saturation === 'number'
            ? { filmGrainSaturation: Number((titleParams as Record<string, unknown>).film_grain_saturation) } : {}),
          ...(typeof titleExtras.voice_clone_enabled === 'boolean'
            ? { voiceCloneEnabled: titleExtras.voice_clone_enabled } : {}),
          ...(titleExtras.voice_clone_mode === 'single' || titleExtras.voice_clone_mode === 'two'
            ? { voiceCloneMode: titleExtras.voice_clone_mode } : {}),
          ...(Array.isArray(titleExtras.voice_clone_refs) ? {
            voiceCloneRefs: titleVoicePaths.map(path => ({ filename: _assetName(path, 'Voice reference'), path })),
          } : {}),
          ...(typeof titleParams.repeat_generation === 'number'
            ? { outputCount: titleParams.repeat_generation } : {}),
        }))
      }
    } else if (titleParams && (state.modelOptionsLoading || state.modelOptions?.model_type !== modelType)) {
      _titleGenerationContextEpoch += 1
      _modelOptionsSeq += 1
      get().loadModelOptions(modelType, preserveDefaultsSince)
      void _applyModelDefaults(get, set, modelType, preserveDefaultsSince)
    }

    const finalState = get()
    if (modelType && finalState.params.model_type === modelType && !sfxModelTypes.has(modelType)) {
      if (!selectedDuringEntry) get().loadLoras(modelType)
      if (finalState.modelOptions?.model_type !== modelType && !finalState.modelOptionsLoading) {
        get().loadModelOptions(modelType, titleParams ? preserveDefaultsSince : undefined)
        void _applyModelDefaults(get, set, modelType, titleParams ? preserveDefaultsSince : undefined)
      }
    }
    _persistStickyStudioPreferences(get())
  },
  leaveTitleGenerationContext: () => {
    const context = get().titleGenerationContext
    if (!context) return
    const restoredModelType = String(context.params.model_type || '')
    const hasRestoredOptions = context.modelOptions?.model_type === restoredModelType
    const preserveRestoredParams = { ...context.params } as GenerateParams
    for (const field of [..._PRIMARY_MODEL_DEFAULT_FIELDS, 'custom_settings']) {
      delete (preserveRestoredParams as unknown as Record<string, unknown>)[field]
    }
    _titleGenerationContextActive = false
    _titleGenerationContextEpoch += 1
    _modelOptionsSeq += 1
    _loraLoadSeq += 1
    set({
      titleGenerationContext: null,
      titleGenerationContextParamsHydrationKey: null,
      generationMode: context.generationMode,
      studioVideoWorkflow: context.workflow,
      studioVideoCreateRoute: context.studioVideoCreateRoute,
      studioVideoEffectiveCreateRoute: context.studioVideoEffectiveCreateRoute,
      studioVideoModelPerCreateRoute: context.studioVideoModelPerCreateRoute,
      studioVideoRouteNotice: context.studioVideoRouteNotice,
      selectedModelPerMode: context.selectedModelPerMode,
      savedLoraPerMode: context.savedLoraPerMode,
      savedParamsPerMode: context.savedParamsPerMode,
      savedPromptPerMode: context.savedPromptPerMode,
      videoSubModeStash: context.videoSubModeStash,
      modelOptions: context.modelOptions,
      modelOptionsLoading: false,
      modelsLoadError: context.modelsLoadError,
      params: {
        ...context.params,
        image_mode: context.workflow === 'extend' ? 3
          : context.workflow === 'blend' ? 4 : context.params.image_mode,
        _studio_video_workflow: context.workflow,
        _studio_title_settings: undefined,
      },
      loraWeights: context.loraWeights,
      availableLoras: context.availableLoras,
      lorasLoading: false,
      resolutionPreset: context.resolutionPreset,
      aspectRatio: context.aspectRatio,
      durationSeconds: context.durationSeconds,
      slidingWindowSeconds: context.slidingWindowSeconds,
      slidingWindowOverlap: context.slidingWindowOverlap,
      slidingWindowLocked: context.slidingWindowLocked,
      restoredWindowSelectionKey: context.restoredWindowSelectionKey,
      h3WindowPlan: context.h3WindowPlan,
      h3WindowOverrides: context.h3WindowOverrides,
      promptEnhanceError: context.promptEnhanceError,
      startImage: context.startImage,
      endImage: context.endImage,
      continueVideo: context.continueVideo,
      continueVideoPath: context.continueVideoPath,
      continueVideoUrl: context.continueVideoUrl,
      continueVideoDuration: context.continueVideoDuration,
      audioGuideFilename: context.audioGuideFilename,
      imageRefs: context.imageRefs,
      imageRefType: context.imageRefType,
      removeBackgroundRefs: context.removeBackgroundRefs,
      guideVideoFps: context.guideVideoFps,
      clips: context.clips,
      singlePromptMode: context.singlePromptMode,
      spatialUpsampling: context.spatialUpsampling,
      filmGrainIntensity: context.filmGrainIntensity,
      filmGrainSaturation: context.filmGrainSaturation,
      voiceCloneEnabled: context.voiceCloneEnabled,
      voiceCloneMode: context.voiceCloneMode,
      voiceCloneRefs: context.voiceCloneRefs,
      outputCount: context.outputCount,
      inferenceStepsPerModel: context.inferenceStepsPerModel,
      kreaIdentitySettingsPerModel: context.kreaIdentitySettingsPerModel,
      h3OptimizationPreferences: context.h3OptimizationPreferences,
    })
    if (restoredModelType && !sfxModelTypes.has(restoredModelType)) {
      if (!hasRestoredOptions) {
        get().loadModelOptions(restoredModelType, preserveRestoredParams)
        void _applyModelDefaults(get, set, restoredModelType, preserveRestoredParams)
      } else if (context.modelOptionsLoading) {
        get().loadModelOptions(restoredModelType, preserveRestoredParams)
        void _applyModelDefaults(get, set, restoredModelType, preserveRestoredParams)
      } else if (_startupDefaultsPending?.modelType === restoredModelType) {
        void _applyModelDefaults(get, set, restoredModelType, preserveRestoredParams)
      }
      if (context.lorasLoading) get().loadLoras(restoredModelType)
    }
    _persistStickyStudioPreferences(get())
  },
  studioVideoCreateRoute: 'auto',
  studioVideoEffectiveCreateRoute: 'generate',
  studioVideoModelPerCreateRoute: _initialStudioVideoRoutePreferences.models,
  studioVideoRouteNotice: null,
  setStudioVideoCreateRoute: () => {
    const before = get()
    const previousRoute = before.studioVideoEffectiveCreateRoute
    const previousModel = String(before.params.model_type || '')
    const modelPreferences = {
      ...before.studioVideoModelPerCreateRoute,
      ...(previousModel ? { [previousRoute]: previousModel } : {}),
    }
    set({
      studioVideoCreateRoute: 'auto',
      studioVideoModelPerCreateRoute: modelPreferences,
      studioVideoRouteNotice: null,
    })
    _saveStudioVideoRoutePreferences({ route: 'auto', models: modelPreferences })
    get().reconcileStudioVideoCreateRoute('Inputs changed')
  },
  reconcileStudioVideoCreateRoute: (reason = 'Inputs changed') => {
    const state = get()
    if (
      state.generationMode !== 'video'
      || !['frames', 'references', 'avatar'].includes(state.studioVideoWorkflow)
      || Number(state.params.image_mode) !== 0
    ) return
    const inputState = _studioCreateInputState(state)
    const previousRoute = state.studioVideoEffectiveCreateRoute
    const previousModel = String(state.params.model_type || '')
    const routeChanged = inputState.desired !== previousRoute
    const modelPreferences = {
      ...state.studioVideoModelPerCreateRoute,
      ...(routeChanged && previousModel ? { [previousRoute]: previousModel } : {}),
    }
    set({
      studioVideoCreateRoute: 'auto',
      studioVideoEffectiveCreateRoute: inputState.desired,
      studioVideoModelPerCreateRoute: modelPreferences,
      studioVideoRouteNotice: inputState.conflict ? {
        message: `${reason}: fixed frame guidance and flexible references cannot be used in one generation. Remove one of those input roles to continue.`,
        previousRoute,
        previousModel,
        undoable: false,
      } : null,
    })
    _saveStudioVideoRoutePreferences({ route: 'auto', models: modelPreferences })
    const targetModel = _resolveStudioCreateModel(get(), inputState)
    if (targetModel && targetModel !== previousModel) get().selectModel(targetModel)
  },
  undoStudioVideoRoute: () => {
    const notice = get().studioVideoRouteNotice
    if (!notice) return
    const modelPreferences = {
      ...get().studioVideoModelPerCreateRoute,
      [notice.previousRoute]: notice.previousModel,
    }
    set({
      studioVideoCreateRoute: 'auto',
      studioVideoEffectiveCreateRoute: notice.previousRoute,
      studioVideoModelPerCreateRoute: modelPreferences,
      studioVideoRouteNotice: null,
    })
    _saveStudioVideoRoutePreferences({ route: 'auto', models: modelPreferences })
    if (
      notice.previousModel
      && get().enabledModels.has(notice.previousModel)
      && notice.previousModel !== get().params.model_type
    ) get().selectModel(notice.previousModel)
    get().reconcileStudioVideoCreateRoute('Inputs changed')
  },
  clearStudioVideoRouteNotice: () => set({ studioVideoRouteNotice: null }),
  selectStudioVideoModel: (modelType) => {
    const state = get()
    const model = state.models.find(candidate => candidate.model_type === modelType)
    const inputState = _studioCreateInputState(state)
    if (!modelSupportsStudioVideoMediaIntent(model, inputState)) return
    const route = inputState.desired
    const modelPreferences = {
      ...state.studioVideoModelPerCreateRoute,
      [route]: modelType,
    }
    set({
      studioVideoCreateRoute: 'auto',
      studioVideoEffectiveCreateRoute: route,
      studioVideoModelPerCreateRoute: modelPreferences,
      studioVideoRouteNotice: null,
    })
    _saveStudioVideoRoutePreferences({ route: 'auto', models: modelPreferences })
    get().selectModel(modelType)
  },
  setStudioVideoWorkflow: (workflow) => {
    if (get().titleGenerationContext && workflow !== 'titles') {
      get().leaveTitleGenerationContext()
    }
    const previousWorkflow = get().studioVideoWorkflow
    const persist = () => _persistStickyStudioPreferences(get())

    if (workflow === 'titles') {
      if (get().generationMode !== 'video') get().setGenerationMode('video')
      const state = get()
      get().enterTitleGenerationContext(
        state.titleGenerationContext ? undefined : _titleModelTypeFromSettings(state.params._studio_title_settings),
      )
      persist()
      return
    }

    set(state => {
      const leavingAvatar = previousWorkflow === 'avatar' && workflow !== 'avatar'
      const imageMode = Number(state.params.image_mode) || 0
      const savedSubMode = state.videoSubModeStash[imageMode]
      return {
        studioVideoWorkflow: workflow,
        ...(previousWorkflow === 'titles' ? {
          params: { ...state.params, _studio_title_settings: undefined },
        } : leavingAvatar ? {
          params: { ...state.params, audio_prompt_type: String(state.params.audio_prompt_type || '').replace(/B/g, '') },
        } : {}),
        ...(leavingAvatar && savedSubMode ? {
          videoSubModeStash: {
            ...state.videoSubModeStash,
            [imageMode]: {
              ...savedSubMode,
              params: {
                ...savedSubMode.params,
                audio_prompt_type: String(savedSubMode.params.audio_prompt_type || '').replace(/B/g, ''),
              },
            },
          },
        } : {}),
      }
    })

    if (workflow === 'animate') {
      if (get().generationMode !== 'video') get().setGenerationMode('video')
      if (get().params.model_type !== 'viggle_animate') _preViggleVideoModel = get().params.model_type
      set(state => ({studioVideoWorkflow: workflow, params: {...state.params,
        image_mode: 0, _studio_video_workflow: workflow,
        _duration_planning_mode: state.params._studio_video_workflow === 'animate'
          ? state.params._duration_planning_mode ?? 'auto' : 'auto',
        audio_prompt_type: ['', 'K', 'A'].includes(state.params.audio_prompt_type || '') ? state.params.audio_prompt_type : ''}}))
      if (get().params.model_type !== 'viggle_animate') get().selectModel('viggle_animate')
      get().setAspectRatio('auto')
      persist()
      return
    }

    if (workflow === 'frames' || workflow === 'references' || workflow === 'avatar' || workflow === 'extend' || workflow === 'blend') {
      if (get().generationMode !== 'video') get().setGenerationMode('video')
      if (previousWorkflow === 'avatar' && (workflow === 'extend' || workflow === 'blend')) {
        const targetModel = _resolveStudioCreateModel(get(), {
          workflow: 'frames', desired: 'guided', hasFrameGuidance: true,
          hasOmniReferences: false, hasAudioDrive: false,
        })
        if (targetModel && !isLongCatAvatarModel({ model_type: targetModel })) get().selectModel(targetModel)
      }
      if (previousWorkflow === 'titles' && workflow === 'frames') {
        const saved = get().videoSubModeStash[0]
        if (saved) {
          const restoredParams = {
            ...saved.params,
            image_mode: 0,
            _studio_title_settings: undefined,
            _studio_video_workflow: 'frames' as const,
            ...(saved.params._studio_video_workflow === 'avatar' ? {
              audio_prompt_type: String(saved.params.audio_prompt_type || '').replace(/B/g, ''),
            } : {}),
          }
          set(state => ({
            videoSubModeStash: {
              ...state.videoSubModeStash,
              0: { ...saved, params: restoredParams },
            },
            params: {
              ...restoredParams,
              model_type: state.params.model_type,
              activated_loras: state.params.activated_loras,
              loras_multipliers: state.params.loras_multipliers,
            },
            startImage: saved.startImage,
            endImage: saved.endImage,
            continueVideo: saved.continueVideo,
            continueVideoPath: saved.continueVideoPath,
            continueVideoUrl: saved.continueVideoUrl,
            continueVideoDuration: saved.continueVideoDuration,
            audioGuideFilename: saved.audioGuideFilename,
            imageRefs: saved.imageRefs,
            imageRefType: saved.imageRefType,
            removeBackgroundRefs: saved.removeBackgroundRefs,
            durationSeconds: saved.durationSeconds,
            slidingWindowSeconds: saved.slidingWindowSeconds,
            slidingWindowOverlap: saved.slidingWindowOverlap,
            clips: saved.clips,
            singlePromptMode: saved.singlePromptMode,
          }))
        }
      }
      if (get().params.model_type === 'viggle_animate') {
        const restore = [_preViggleVideoModel, get().studioVideoModelPerCreateRoute.omni,
          'minimax_h3_ref2va_fused_turbo', 'minimax_h3_ref2va'].find(type =>
          type && type !== 'viggle_animate' && enabledModelsForContext(get(), `video:${workflow}`).has(type)
          && get().models.some(model => model.model_type === type))
        if (restore) get().selectModel(restore)
      }
      const imageMode = workflow === 'extend' ? 3 : workflow === 'blend' ? 4 : 0
      if (Number(get().params.image_mode) !== imageMode) {
        get().setParam('image_mode', imageMode)
      }
      set(state => ({
        studioVideoWorkflow: workflow,
        params: {
          ...state.params,
          _studio_video_workflow: workflow,
        },
      }))
      if (workflow === 'frames' || workflow === 'references' || workflow === 'avatar') {
        get().reconcileStudioVideoCreateRoute(`${workflow === 'references' ? 'References' : workflow === 'avatar' ? 'Avatar' : 'Frames'} workflow opened`)
      }
      if (workflow === 'extend' || workflow === 'blend') {
        const s = get()
        const choices = getModelGroupsForVisibilityScope(`video:${workflow}`, s.families, s.models)
          .flatMap(group => group.models).filter(model => enabledModelsForContext(s, `video:${workflow}`).has(model.model_type)
            && (!model.nsfw_only || s.servicesConfig?.nsfw_mode))
        if (!choices.some(model => model.model_type === s.params.model_type) && choices[0]) get().selectModel(choices[0].model_type)
      }
      persist()
      return
    }

    if (workflow === 'upscale') {
      set(state => ({
        toolsTool: 'upscale',
        toolsUpscaleMedia: 'video',
        ...(state.toolsUpscaleMedia === 'image' ? {
          toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null,
        } : {}),
      }))
      if (get().generationMode !== 'tools') get().setGenerationMode('tools')
      persist()
      return
    }

    if (workflow === 'film_grain') {
      set(state => ({
        toolsTool: 'film_grain',
        toolsUpscaleMedia: 'video',
        filmGrainIntensity: state.filmGrainIntensity > 0
          ? state.filmGrainIntensity
          : 0.15,
        ...(state.toolsUpscaleMedia === 'image' ? {
          toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null,
        } : {}),
      }))
      if (get().generationMode !== 'tools') get().setGenerationMode('tools')
      persist()
      return
    }

    const editMode: import('../types').EditSubMode = workflow === 'prompt_edit'
      ? 'edit_anything'
      : workflow === 'repaint'
        ? 'restyle'
        : workflow
    if (get().generationMode !== 'avatar') get().setGenerationMode('avatar')
    get().setEditSubMode(editMode)
    persist()
  },
  studioImageWorkflow: 'generate' as StudioImageWorkflow,
  setStudioImageWorkflow: (workflow) => {
    ++kreaPickerRequest
    if (get().explicitKreaBase || get().kreaPickerError) set({ explicitKreaBase: null, kreaPickerError: '' })
    const enteringImageEdit = workflow === 'image_edit'
      && (get().generationMode !== 'image' || get().studioImageWorkflow !== 'image_edit')
    if (workflow === 'upscale') {
      set(state => ({
        studioImageWorkflow: 'upscale',
        toolsTool: 'upscale',
        toolsUpscaleMedia: 'image',
        ...(state.toolsUpscaleMedia === 'video' ? {
          toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null,
        } : {}),
      }))
      if (get().generationMode !== 'tools') get().setGenerationMode('tools')
      _persistStickyStudioPreferences(get())
      return
    }

    if (get().generationMode !== 'image') get().setGenerationMode('image')
    if (workflow === 'image_edit') {
      if (enteringImageEdit) useStudioImageEdit.getState().setShowGallery(true)
      if (get().studioImageWorkflow !== 'image_edit') get().setEnhanceOnGeneration(false)
    }
    set(state => ({
      studioImageWorkflow: workflow,
      params: {
        ...state.params,
        ...(state.studioImageWorkflow === 'image_edit' && workflow !== 'image_edit' ? {
          image_refs: undefined, image_mask: undefined, video_prompt_type: '', _studio_image_edit: undefined,
        } : {}),
        image_mode: workflow === 'inpaint' || workflow === 'outpaint' ? 2 : 1,
        _studio_image_workflow: workflow,
      },
    }))
    _persistStickyStudioPreferences(get())
  },
  editSubMode: 'retake' as import('../types').EditSubMode,
  setEditSubMode: (mode: import('../types').EditSubMode) => {
    const s = get()
    const prev = s.editSubMode
    const enabled = enabledModelsForContext(s, getModelVisibilityScope({ ...s, editSubMode: mode }))
    set({ editSubMode: mode })
    if (s.generationMode !== 'avatar') return
    if (mode === 'outpaint') {
      // Entering the edit workspace can restore its last Repaint/Recast model.
      // Reconcile against the same choices shown by the Outpaint selector.
      const compatible = getFamiliesForMode('avatar', s.families, mode).flatMap(family =>
        getModelsForFamily(family.id, s.models, 'avatar', mode)).filter(model => enabled.has(model.model_type) && (!model.nsfw_only || s.servicesConfig?.nsfw_mode))
      if (!compatible.some(model => model.model_type === s.params.model_type)) {
        const preferred = compatible.find(model => model.model_type === _preScail2AvatarModel)
          || compatible[0]
        if (preferred) get().selectModel(preferred.model_type)
      }
      return
    }
    const current = (s.params.model_type as string) || ''
    const currentRemakeMode = remakeEditSubMode(current)
    const isViggleRemake = currentRemakeMode !== null
    if (mode === prev && !isViggleRemake) return
    if (isViggleRemake) {
      if (currentRemakeMode === mode && enabled.has(current)) return
      if (mode === 'restyle') _preScail2AvatarModel = current
      const candidates = getFamiliesForMode('avatar', s.families, mode).flatMap(family =>
        getModelsForFamily(family.id, s.models, 'avatar', mode),
      ).filter(model => enabled.has(model.model_type)
        && (!model.nsfw_only || s.servicesConfig?.nsfw_mode))
      const remakeTarget = mode === 'recast' ? 'viggle_remake_swap'
        : mode === 'edit_anything' ? 'viggle_remake_edit' : ''
      const preferred = mode === 'restyle' ? ['scail2_14B_fast', 'scail2_14B']
        : mode === 'recast' ? ['scail2_14B_recast_fast', 'scail2_14B']
          : ['ltx2_22B_distilled_1_1']
      const target = candidates.find(model => model.model_type === remakeTarget)
        || candidates.find(model => preferred.includes(model.model_type))
        || candidates[0]
      if (target && target.model_type !== current) get().selectModel(target.model_type)
      return
    }
    // Recast uses SCAIL-2 Replace; Repaint uses the proven SCAIL-2 Animate
    // path from Studio Video/Frames. Swap recipes when moving between those
    // modes and restore the previous LTX edit model when leaving both.
    const isScail2 = (mt: string) => s.models.find(m => m.model_type === mt)?.architecture === 'scail2_14B'
    const enteringScail2Edit = mode === 'recast' || mode === 'restyle'
    const leavingScail2Edit = prev === 'recast' || prev === 'restyle'
    if (enteringScail2Edit) {
      const valid = enabled.has(current) && (mode === 'recast'
        ? current === 'scail2_14B_recast_fast' || current === 'scail2_14B'
        : current === 'scail2_14B_fast' || current === 'scail2_14B')
      if (!valid) {
        if (!leavingScail2Edit && !isScail2(current)) {
          _preScail2AvatarModel = current
        }
        const preferred = mode === 'recast'
          ? 'scail2_14B_recast_fast'
          : 'scail2_14B_fast'
        const target = enabled.has(preferred) && s.models.some(m => m.model_type === preferred)
          ? preferred
          : enabled.has('scail2_14B') && s.models.some(m => m.model_type === 'scail2_14B')
            ? 'scail2_14B'
            : undefined
        if (target) get().selectModel(target)
      }
    } else if (leavingScail2Edit && isScail2(current)) {
      const compatible = getFamiliesForMode('avatar', s.families, mode).flatMap(family =>
        getModelsForFamily(family.id, s.models, 'avatar', mode),
      ).filter(model => enabled.has(model.model_type)
        && (!model.nsfw_only || s.servicesConfig?.nsfw_mode))
      const remakeCounterpart = mode === 'edit_anything' && remakeEditSubMode(_preScail2AvatarModel) === 'recast'
        ? 'viggle_remake_edit' : ''
      const restore = compatible.some(model => model.model_type === remakeCounterpart)
        ? remakeCounterpart
        : _preScail2AvatarModel && compatible.some(model => model.model_type === _preScail2AvatarModel)
          ? _preScail2AvatarModel
        : compatible.find(model => model.model_type === 'ltx2_22B_distilled_1_1')?.model_type
          || compatible[0]?.model_type
      if (restore) get().selectModel(restore)
    }
  },
  editVideoPath: '',
  editVideoUrl: '',
  editVideoFile: null,
  editVideoDuration: 0,
  editVideoResolution: '',
  editStartTime: 0,
  editEndTime: 5,
  editRetakeStrength: 0.85,
  editPromptStrength: 3.5,
  editAnythingLoraStrength: 1.0,
  editAnythingStartAnchor: null,
  editAnythingEndAnchor: null,
  editRepaintFrameFile: null,
  editRepaintFramePath: '',
  editRepaintFrameUrl: '',
  editRepaintMappings: [],
  editRepaintResolutionProfile: '480p',
  setEditRepaintFrame: (file, path, url) => set({
    editRepaintFrameFile: file,
    editRepaintFramePath: path,
    editRepaintFrameUrl: url,
  }),
  setEditRepaintMappings: mappings => set({
    editRepaintMappings: mappings.slice(0, 5),
  }),
  editRecastTarget: 'person',
  editRecastPersonCount: 1,
  editRecastRefFile: null,
  editRecastRefPath: '',
  editRecastRefUrl: '',
  editRecastMappings: [{ ...DEFAULT_RECAST_MAPPING }],
  editRecastRefAligned: false,
  editRecastIsolateReference: true,
  editRecastAutoFaceDetail: true,
  editRecastEnhancePrompt: false,
  editRecastProtectBystanders: false,
  editRecastPreserveBystanders: true,
  editRecastUseRelighting: false,
  editRecastResolutionProfile: '480p',
  setEditRecastMappings: mappings => set({
    editRecastMappings: mappings,
    editRecastTarget: mappings[0]?.target || 'person',
    editRecastPersonCount: Math.min(5, Math.max(1, mappings.length || 1)),
    editRecastRefFile: mappings[0]?.refFile || null,
    editRecastRefPath: mappings[0]?.refPath || '',
    editRecastRefUrl: mappings[0]?.refUrl || '',
    editRecastRefAligned: mappings[0]?.referenceAlignedToSource === true,
  }),
  setEditRecastRef: (file, path, url, aligned = false) => set(s => ({
    editRecastRefFile: file,
    editRecastRefPath: path,
    editRecastRefUrl: url,
    editRecastRefAligned: aligned,
    editRecastMappings: [
      {
        ...(s.editRecastMappings[0] || DEFAULT_RECAST_MAPPING),
        refFile: file,
        refPath: path,
        refUrl: url,
        referenceAlignedToSource: aligned,
      },
      ...s.editRecastMappings.slice(1),
    ],
  })),
  editReturnTarget: null,
  setEditAnythingStartAnchor: (path: string | null) => set({ editAnythingStartAnchor: path }),
  setEditAnythingEndAnchor: (path: string | null) => set({ editAnythingEndAnchor: path }),
  sendFrameToImageMode: async (which: 'start' | 'end' | 'recast' | 'repaint' | 'animate' | 'remake', frameSeconds?: number) => {
    const state = get()
    const clipPath = which === 'animate' || which === 'remake'
      ? (which === 'remake' ? state.editVideoPath || state.params.video_guide : state.params.video_guide)
      : state.editVideoPath
    if (!clipPath) {
      console.error('Edit Anything: no source video loaded')
      return
    }
    if (which === 'animate' && !viggleSourceReady(state.params, state.activeWorkspace)) {
      throw new Error('Wait for the control video to finish checking before choosing a frame.')
    }
    const animateTimeline = viggleTimeline(state.params, state.activeWorkspace)
    const remakeStart = Number(state.params.viggle_trim_start ?? state.editStartTime ?? 0)
    const remakeEnd = Number(state.params.viggle_trim_end ?? state.editEndTime ?? state.editVideoDuration ?? 0)
    const selectedRemakeFrame = Number.isFinite(frameSeconds) ? Number(frameSeconds) : remakeStart
    const startTime = which === 'animate' ? animateTimeline.frame
      : which === 'remake' ? selectedRemakeFrame : state.editStartTime || 0
    const endTime = which === 'animate' ? animateTimeline.end || startTime + 1
      : which === 'remake' ? remakeEnd : state.editEndTime || state.editVideoDuration || 0
    if (endTime <= startTime) {
      console.error('Edit Anything: invalid trim range')
      return
    }
    if (which === 'remake' && (startTime < remakeStart || startTime >= remakeEnd)) {
      throw new Error('Choose a Remake keyframe inside the selected source range.')
    }
    if (which === 'remake') {
      const times = Array.isArray(state.params.viggle_remake_frame_times)
        ? state.params.viggle_remake_frame_times.map(Number) : []
      if (!times.some(time => Number.isFinite(time) && Math.abs(time - startTime) < 0.05)
        && (Array.isArray(state.params.image_refs) ? state.params.image_refs.length : 0) >= 4) {
        throw new Error('Remake supports up to four edited keyframes. Remove one before adding another.')
      }
    }

    // Snapshot user's current image-mode reference state BEFORE the
    // hijack so we can restore it on return / skip / cancel and not
    // disturb their non-Edit-Anything Image-mode workflow.
    const savedImageRefs = state.imageRefs
    const savedImageRefType = state.imageRefType

    // Decide which timestamp to grab. End frame is one frame INSIDE the
    // exclusive end (at -0.04s = ~one frame at 25fps) so it matches what
    // the retake pipeline will pin during inference.
    const tStart = which === 'end' ? Math.max(0, endTime - 0.04) : startTime
    try {
      let framePath = ''
      let frameUrl = ''
      // Repaint can refine its existing edited frame. The first trip starts
      // from the source trim frame; later trips start from the applied result.
      if (which === 'repaint' && state.editRepaintFramePath) {
        framePath = state.editRepaintFramePath
        const frameName = framePath.replace(/\\/g, '/').split('/').pop() || ''
        frameUrl = state.editRepaintFrameUrl || api.getFileUrl(frameName)
      } else {
        const res = await fetch('/api/v1/extract-frames', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            video_path: clipPath,
            ...(which === 'end' ? { end_time: tStart } : { start_time: tStart }),
          }),
        })
        if (!res.ok) throw new Error(`extract-frames failed: ${res.status}`)
        const data = await res.json()
        framePath = (which === 'end' ? data.end_path : data.start_path) as string
        frameUrl = (which === 'end' ? data.end_url : data.start_url) as string
      }

      // Use setGenerationMode rather than poking generationMode directly.
      // This is the proper switch — it picks the right model for image
      // mode (auto-restoring the user's last image-mode model or the
      // family default), reloads LoRAs, and resets image_mode + the
      // resolution/aspect presets that go with image generation. Without
      // this, the model stays on whatever LTX-2 video model was active.
      get().setGenerationMode('image')

      // Load the extracted frame into Image mode's REFERENCE images list
      // (the "Reference Images" drop zone in the sidebar). This is the
      // i2i / image-edit input slot — distinct from video mode's
      // image_start (which is i2v's "first frame"). ImageRefSection's
      // own useEffect picks the right imageRefType when imageRefs goes
      // from empty to populated; we leave that to it.
      const blob = await fetch(frameUrl).then(r => r.blob())
      const file = new File([blob], `${which}_frame.png`, { type: blob.type || 'image/png' })
      set(s => ({
        // Replace any pre-existing refs with just our extracted frame
        // for the duration of the round-trip. Restored from the
        // editReturnTarget snapshot when we return.
        imageRefs: [file],
        imageRefType: '',  // let ImageRefSection re-set the default for the new model
        // Make sure no stale i2v fields are populated — those would land
        // in video mode's i2v slot, which isn't what we want here.
        startImage: null,
        params: { ...s.params, image_start: '', image_mode: 1,
          ...(which === 'animate' ? {prompt: 'Replace the character from source image with character from the second image. Preserve the exact pose, body orientation, props, background, camera framing, lighting and image dimensions from the source image.'}
            : which === 'remake' ? {prompt: `${String(state.params.prompt || '').trim() || 'Apply the requested Remake change to this source frame.'}\n\nKeep the source pose, camera, background, lighting and frame composition; make only the requested replacement.`} : {}) },
        editReturnTarget: {
          anchor: which,
          framePath,
          clipPath,
          startTime,
          endTime,
          savedImageRefs,
          savedImageRefType,
          previousImages: state.outputs.filter(output => output.type === 'image').map(output => output.name),
          ...(which === 'animate' ? {savedResolutionPreset: state.resolutionPreset} : {}),
          ...(which === 'remake' ? {frameSeconds: startTime} : {}),
        },
      }))
    } catch (e) {
      console.error('Failed to send frame to Image mode:', e)
      if (which === 'animate' || which === 'remake') throw e
    }
  },
  applyOutputAsAnchor: async () => {
    const state = get()
    const target = state.editReturnTarget
    if (!target) return
    // Find the latest image-mode output (newest first in the outputs list).
    const latestImage = state.outputs.find(o => o.type === 'image'
      && (target.anchor !== 'animate' || !target.previousImages?.includes(o.name)))
    if (!latestImage) {
      console.error('Edit Anything return: no image-mode output yet to apply')
      return
    }
    // The backend resolver in /api/v1/edit-anything will look in the
    // active workspace's outputs/ for a bare filename, so passing the
    // gallery name is enough.
    const outputPath = latestImage.name

    if (target.anchor === 'animate') {
      const blob = await fetch(latestImage.url).then(response => {
        if (!response.ok) throw new Error('Could not read the edited image')
        return response.blob()
      })
      const uploaded = await api.uploadImage(new File([blob], latestImage.name, {type: blob.type || 'image/png'}))
      get().setGenerationMode('video')
      get().setStudioVideoWorkflow('animate')
      get().setResolutionPreset(target.savedResolutionPreset ?? '480p')
      get().setParam('_viggle_edited_frame', uploaded.path)
      get().setParam('viggle_character', undefined)
      get().setParam('_viggle_prepared', undefined)
      set({editReturnTarget: null, imageRefs: target.savedImageRefs, imageRefType: target.savedImageRefType})
      return
    }

    if (target.anchor === 'remake') {
      const blob = await fetch(latestImage.url).then(response => {
        if (!response.ok) throw new Error('Could not read the edited image')
        return response.blob()
      })
      const uploaded = await api.uploadImage(new File([blob], latestImage.name, {type: blob.type || 'image/png'}))
      get().setGenerationMode('avatar')
      const current = get().params
      const oldPaths = Array.isArray(current.image_refs)
        ? current.image_refs.filter((path): path is string => typeof path === 'string' && path.trim().length > 0) : []
      const oldTimes = Array.isArray(current.viggle_remake_frame_times)
        ? current.viggle_remake_frame_times.map(Number) : []
      const entries = oldPaths.map((path, index) => ({path, time: oldTimes[index]}))
        .filter(entry => Number.isFinite(entry.time))
      const time = Number(target.frameSeconds)
      if (!Number.isFinite(time)) throw new Error('This Remake keyframe has no valid source timestamp.')
      if (entries.length >= 4 && !entries.some(entry => Math.abs(entry.time - time) < 0.05)) {
        throw new Error('Remake supports up to four edited keyframes. Remove one before adding another.')
      }
      const existing = entries.findIndex(entry => Math.abs(entry.time - time) < 0.05)
      if (existing >= 0) entries[existing] = {path: uploaded.path, time}
      else entries.push({path: uploaded.path, time})
      entries.sort((left, right) => left.time - right.time)
      set(state => ({
        studioVideoWorkflow: 'recast',
        editSubMode: 'recast',
        editReturnTarget: null,
        imageRefs: target.savedImageRefs,
        imageRefType: target.savedImageRefType,
        params: {...state.params,
          image_refs: entries.map(entry => entry.path),
          viggle_remake_frame_times: entries.map(entry => entry.time)},
      }))
      return
    }

    if (target.anchor === 'recast') {
      set(s => ({
        editRecastRefFile: null,
        editRecastRefPath: outputPath,
        editRecastRefUrl: latestImage.url,
        editRecastRefAligned: true,
        editRecastMappings: [
          {
            ...(s.editRecastMappings[0] || DEFAULT_RECAST_MAPPING),
            refFile: null,
            refPath: outputPath,
            refUrl: latestImage.url,
            referenceAlignedToSource: true,
          },
          ...s.editRecastMappings.slice(1),
        ],
      }))
    } else if (target.anchor === 'repaint') {
      set({
        editRepaintFrameFile: null,
        editRepaintFramePath: outputPath,
        editRepaintFrameUrl: latestImage.url,
      })
    } else if (target.anchor === 'start') {
      set({ editAnythingStartAnchor: outputPath })
    } else {
      set({ editAnythingEndAnchor: outputPath })
    }

    // Restore the user's pre-round-trip image-mode reference state and
    // switch back to Edit Anything. setGenerationMode handles the model
    // swap so they land back on their video model with the right LoRAs.
    get().setGenerationMode('avatar')
    set({
      editSubMode: target.anchor === 'recast'
        ? 'recast'
        : target.anchor === 'repaint'
          ? 'restyle'
          : 'edit_anything',
      editReturnTarget: null,
      imageRefs: target.savedImageRefs,
      imageRefType: target.savedImageRefType,
    })
  },
  skipAnchorPhase: () => {
    // Skip = return to Edit Anything without setting the anchor. Empty
    // slot → ltx2.py falls back to the source-extracted frame at
    // generation time (the morph-from-source default).
    const target = get().editReturnTarget
    if (target?.anchor === 'animate') {
      get().setGenerationMode('video')
      get().setStudioVideoWorkflow('animate')
      get().setResolutionPreset(target.savedResolutionPreset ?? '480p')
      set({editReturnTarget: null, imageRefs: target.savedImageRefs, imageRefType: target.savedImageRefType})
      return
    }
    if (target?.anchor === 'remake') {
      get().setGenerationMode('avatar')
      set({studioVideoWorkflow: 'recast', editSubMode: 'recast', editReturnTarget: null,
        imageRefs: target.savedImageRefs, imageRefType: target.savedImageRefType})
      return
    }
    get().setGenerationMode('avatar')
    set({
      editSubMode: target?.anchor === 'recast'
        ? 'recast'
        : target?.anchor === 'repaint'
          ? 'restyle'
          : 'edit_anything',
      editReturnTarget: null,
      ...(target ? { imageRefs: target.savedImageRefs, imageRefType: target.savedImageRefType } : {}),
    })
  },
  cancelAnchorReturn: () => {
    const target = get().editReturnTarget
    if (target?.anchor === 'animate' || target?.anchor === 'remake') { get().skipAnchorPhase(); return }
    get().setGenerationMode('avatar')
    set({
      editSubMode: target?.anchor === 'recast'
        ? 'recast'
        : target?.anchor === 'repaint'
          ? 'restyle'
          : 'edit_anything',
      editReturnTarget: null,
      ...(target ? { imageRefs: target.savedImageRefs, imageRefType: target.savedImageRefType } : {}),
    })
  },
  editRetakeEngine: 'native' as const,
  editRegenerateAudio: true,
  editSamTarget: '',
  editInvertMask: false,
  editMasksPath: null,
  editMaskPreview: null,
  editDetectedTarget: '',
  continueVideo: null,
  continueVideoPath: '',
  continueVideoUrl: '',
  continueVideoDuration: 0,
  videoSubModeStash: {},
  setContinueVideo: (file, path, url, duration) => set({
    continueVideo: file, continueVideoPath: path, continueVideoUrl: url, continueVideoDuration: duration,
  }),
  clearContinueVideo: () => {
    // Also strip "V" from image_prompt_type — removing the source video
    // means the user is no longer in extend mode, so any leftover "V"
    // flag would cause the backend to demand a video_source we just
    // cleared. startGeneration has a defensive strip at submit time as
    // well, but cleaning state here keeps things consistent for any UI
    // that reads image_prompt_type directly.
    const currentParams = useStore.getState().params
    const ipt = (currentParams.image_prompt_type as string) || ''
    set({
      continueVideo: null, continueVideoPath: '', continueVideoUrl: '', continueVideoDuration: 0,
      params: {
        ...currentParams,
        video_source: undefined,
        image_prompt_type: ipt.replace(/V/g, ''),
      },
    })
  },
  blendClipA: null, blendClipAPath: '', blendClipAUrl: '', blendClipADuration: 0,
  blendClipB: null, blendClipBPath: '', blendClipBUrl: '', blendClipBDuration: 0,
  blendTransitionSec: 5,
  blendStrengthA: 1.0,
  blendStrengthB: 0.7,
  blendMotionPrefixSec: 1.0,
  blendMotionSuffixSec: 1.0,
  blendAnchorStrength: 0.7,
  setBlendClipA: (file, path, url, duration) => set({
    blendClipA: file, blendClipAPath: path, blendClipAUrl: url, blendClipADuration: duration,
  }),
  setBlendClipB: (file, path, url, duration) => set({
    blendClipB: file, blendClipBPath: path, blendClipBUrl: url, blendClipBDuration: duration,
  }),
  clearBlendClipA: () => set({ blendClipA: null, blendClipAPath: '', blendClipAUrl: '', blendClipADuration: 0 }),
  clearBlendClipB: () => set({ blendClipB: null, blendClipBPath: '', blendClipBUrl: '', blendClipBDuration: 0 }),
  setBlendTransitionSec: (sec) => set({ blendTransitionSec: sec }),
  setBlendStrengthA: (v) => set({ blendStrengthA: v }),
  setBlendStrengthB: (v) => set({ blendStrengthB: v }),
  setBlendMotionPrefixSec: (v) => set({ blendMotionPrefixSec: v }),
  setBlendMotionSuffixSec: (v) => set({ blendMotionSuffixSec: v }),
  setBlendAnchorStrength: (v) => set({ blendAnchorStrength: v }),
  blendMode: 'overlap' as const,
  blendOverlapSec: 3,
  setBlendMode: (mode) => set({ blendMode: mode }),
  setBlendOverlapSec: (sec) => set({ blendOverlapSec: sec }),
  outpaintPadding: { top: 0, bottom: 0, left: 0, right: 0 },
  setOutpaintPadding: (padding) => set({ outpaintPadding: padding }),
  outpaintResolutionPreset: 'auto',
  setOutpaintResolutionPreset: (preset) => set({ outpaintResolutionPreset: preset }),
  // 'source' = canvas matches source aspect (no extension by default)
  outpaintAspect: 'source',
  setOutpaintAspect: (a) => set({ outpaintAspect: a }),
  // Default video box: full canvas (no padding). Will be re-fitted by the
  // OutpaintCanvas when the user picks a non-source aspect.
  outpaintVideoBox: { x: 0, y: 0, w: 1, h: 1 },
  setOutpaintVideoBox: (box) => set({ outpaintVideoBox: box }),
  outpaintTrimStart: 0,
  outpaintTrimEnd: 0,
  setOutpaintTrimStart: (t) => set({ outpaintTrimStart: t }),
  setOutpaintTrimEnd: (t) => set({ outpaintTrimEnd: t }),
  outpaintSourcePreservation: 1.0,
  setOutpaintSourcePreservation: (v) => set({ outpaintSourcePreservation: v }),
  outpaintLoraStrength: 1.0,
  setOutpaintLoraStrength: (v) => set({ outpaintLoraStrength: v }),
  outpaintMaskPreserving: true,
  setOutpaintMaskPreserving: (v) => set({ outpaintMaskPreserving: v }),
  outpaintPreserveSourceAudio: true,
  setOutpaintPreserveSourceAudio: (v) => set({ outpaintPreserveSourceAudio: v }),
  outpaintLockSourcePixels: false,  // default OFF — visible rectangle seam outweighs benefit
  setOutpaintLockSourcePixels: (v) => set({ outpaintLockSourcePixels: v }),
  outpaintTrimSmear: true,  // default ON — fixes the 9-frame stutter at window 1→2 boundary
  setOutpaintTrimSmear: (v) => set({ outpaintTrimSmear: v }),
  outpaintWindowSize: 241,  // LTX-2 default (~10s @ 24fps)
  setOutpaintWindowSize: (v) => set({ outpaintWindowSize: v }),
  outpaintWindowOverlap: 9,  // LTX-2 default
  setOutpaintWindowOverlap: (v) => set({ outpaintWindowOverlap: v }),
  setEditVideoPath: (path) => set({ editVideoPath: path }),
  setEditVideo: (file, path, url, duration, resolution) => set({
    editVideoFile: file, editVideoPath: path, editVideoUrl: url,
    editVideoDuration: duration, editVideoResolution: resolution,
    editEndTime: duration,
  }),
  clearEditVideo: () => set({
    editVideoFile: null, editVideoPath: '', editVideoUrl: '',
    editVideoDuration: 0, editVideoResolution: '', editStartTime: 0, editEndTime: 5,
    editMasksPath: null, editMaskPreview: null, editDetectedTarget: '',
  }),
  musicDescription: '',
  setMusicDescription: (s) => set({ musicDescription: s }),
  musicInstrumental: false,
  setMusicInstrumental: (b) => set(s => {
    const custom = s.params.custom_settings
    const artists = Array.isArray(custom?.artist_loras) ? custom.artist_loras.length > 0 : !!custom?.artist_id
    const resumeArtists = !b && artists && (s.params.model_type === 'yue2' || s.modelOptions?.yue2_composition)
    return {musicInstrumental: b, ...(resumeArtists ? {params: {...s.params, model_mode: 2,
      custom_settings: {...custom, instrumental: false, abc: ''}, audio_prompt_type: '', audio_guide: undefined}} : {})}
  }),
  audioSubMode: 'speech' as import('../types').AudioSubMode,
  selectedModelPerAudioSubMode: {} as Partial<Record<import('../types').AudioSubMode, string>>,
  inferenceStepsPerModel: {},
  kreaIdentitySettingsPerModel: {},
  h3OptimizationPreferences: {
    override_attention: '',
    skip_steps_cache_type: '',
  },
  setAudioSubMode: (subMode) => {
    const { audioSubMode: prevSub, params, models } = get()
    if (subMode === prevSub) return
    // Save current model for the sub-mode we're leaving
    const savedModels = { ...get().selectedModelPerAudioSubMode, [prevSub]: params.model_type }
    // Determine model for target sub-mode
    const audioSubModeDefaults: Record<import('../types').AudioSubMode, string> = {
      speech: 'kugelaudio_0_open',
      music: DEFAULT_MUSIC_MODEL,
      sfx: 'mmaudio_v2',
      mixer: '',  // Mixer doesn't use a model — it's an ffmpeg-based tool
      revoice: '',  // Revoice is a SeedVC post-processing tool
    }
    const saved = savedModels[subMode]
    const scope = getModelVisibilityScope({ ...get(), generationMode: 'audio', audioSubMode: subMode })
    const choices = getModelGroupsForVisibilityScope(scope, get().families, models).flatMap(group => group.models)
      .filter(model => enabledModelsForContext(get(), scope).has(model.model_type) && (!model.nsfw_only || get().servicesConfig?.nsfw_mode))
    const targetModel = subMode === 'mixer' || subMode === 'revoice' ? ''
      : [saved, audioSubModeDefaults[subMode], ...choices.map(model => model.model_type)]
        .find(type => choices.some(model => model.model_type === type))
    set({ audioSubMode: subMode, selectedModelPerAudioSubMode: savedModels })
    if (targetModel && models.some(m => m.model_type === targetModel)) {
      get().selectModel(targetModel)
    }
    _persistStickyStudioPreferences(get())
  },
  selectedModelPerMode: {},
  savedLoraPerMode: {},
  savedParamsPerMode: {},
  savedPromptPerMode: {} as Partial<Record<string, string>>,

  setGenerationMode: (mode) => {
    ++kreaPickerRequest
    if (get().explicitKreaBase || get().kreaPickerError) set({ explicitKreaBase: null, kreaPickerError: '' })
    if (get().titleGenerationContext) {
      if (mode !== 'video') get().leaveTitleGenerationContext()
      else if (get().generationMode === 'video') return
    }
    // Tools is a non-generative post-processing area — it owns no model, so
    // skip the per-mode model/LoRA/params RESTORE machinery entirely. We still
    // SAVE the leaving mode's state (prompt / model / LoRAs / params snapshot)
    // so returning to it restores correctly, leave `params` untouched (no model
    // load, no defaults reset), and persist the *previous* real mode as the
    // landing mode so a reload doesn't drop into Tools with no model loaded.
    if (mode === 'tools') {
      const s = get()
      const prev = s.generationMode
      if (prev === 'tools') { set({ generationMode: 'tools' }); return }
      const paramsSnapshot = _snapshotModeParams(s.params)
      const savedModels = { ...s.selectedModelPerMode, [prev]: s.params.model_type }
      const savedParams = {
        ...s.savedParamsPerMode,
        [prev]: { ...paramsSnapshot, filmGrainIntensity: s.filmGrainIntensity, filmGrainSaturation: s.filmGrainSaturation, durationSeconds: s.durationSeconds },
      }
      const savedLoras = {
        ...s.savedLoraPerMode,
        [prev]: { activated_loras: s.params.activated_loras || [], loras_multipliers: s.params.loras_multipliers || '', loraWeights: s.loraWeights, availableLoras: s.availableLoras },
      }
      const savedPrompts = { ...s.savedPromptPerMode, [prev]: s.params.prompt }
      set({
        generationMode: 'tools',
        selectedModelPerMode: savedModels,
        savedParamsPerMode: savedParams,
        savedLoraPerMode: savedLoras,
        savedPromptPerMode: savedPrompts,
      })
      _saveSettings({ generationMode: prev, selectedModelPerMode: savedModels, savedParamsPerMode: savedParams, savedLoraPerMode: savedLoras, savedPromptPerMode: savedPrompts }, s.loraIdByFilename)
      _persistStickyStudioPreferences(get())
      return
    }
    const { families, models, generationMode: prevMode, params, selectedModelPerMode, savedLoraPerMode, savedParamsPerMode, loraWeights, availableLoras, savedPromptPerMode } = get()
    // Save prompt for the mode we're leaving
    const savedPrompts = { ...savedPromptPerMode, [prevMode]: params.prompt }
    // Save current model + LoRA + params state for the mode we're leaving
    const savedModels = { ...selectedModelPerMode, [prevMode]: params.model_type }
    const savedLoras = {
      ...savedLoraPerMode,
      [prevMode]: {
        activated_loras: params.activated_loras || [],
        loras_multipliers: params.loras_multipliers || '',
        loraWeights,
        availableLoras,
      },
    }
    // Save the FULL params snapshot for the leaving mode. Strip the
    // fields that are tracked separately in their own per-mode state
    // structures (model_type → selectedModelPerMode, prompt →
    // savedPromptPerMode, activated_loras / loras_multipliers →
    // savedLoraPerMode) to avoid double-bookkeeping. Everything else
    // — including repeat_generation, negative_prompt, video_prompt_type,
    // video_guide, image_refs, frames_positions, MMAudio_*, etc. — is
    // captured here so it survives a switch-and-return AND doesn't
    // leak into other modes.
    const paramsSnapshot = _snapshotModeParams(params)
    const savedParams = {
      ...savedParamsPerMode,
      [prevMode]: {
        ...paramsSnapshot,
        filmGrainIntensity: get().filmGrainIntensity,
        filmGrainSaturation: get().filmGrainSaturation,
        // Save durationSeconds per-mode so audio's 600/1800 (Kugel/Scenema
        // slider max) doesn't leak into video on mode-switch back. Audio
        // mode's loadModelOptions still overrides with the slider.max on
        // model select, so this only matters for video/image/avatar.
        durationSeconds: get().durationSeconds,
      },
    }
    // Restore saved model for target mode, or fall back to default
    const savedModel = savedModels[mode]
    const targetEnabledModels = enabledModelsForContext(get(), getModelVisibilityScope({ ...get(), generationMode: mode }))
    const restoredModel = savedModel
      && targetEnabledModels.has(kreaSource(savedModel))
      && models.some(m => m.model_type === savedModel)
      ? savedModel
      : getDefaultModelForMode(mode, families, models, targetEnabledModels)
    const newModelType = restoredModel || params.model_type
    // Restore saved LoRA state for target mode (if same model)
    const restoredLora = savedLoras[mode]
    const sameModel = restoredLora && savedModel === newModelType
    // Restore the saved params snapshot for the target mode. If the
    // user never visited this mode before, fall back to defaultParams
    // (NOT the previous mode's params — that's what caused the leak).
    const restoredSnapshot = savedParams[mode]
    // Extract film grain from snapshot (top-level store state, not in params)
    const restoredFilmGrain = restoredSnapshot
      ? { filmGrainIntensity: restoredSnapshot.filmGrainIntensity ?? 0, filmGrainSaturation: restoredSnapshot.filmGrainSaturation ?? 0.5 }
      : { filmGrainIntensity: 0, filmGrainSaturation: 0.5 }
    // Restore durationSeconds for the target mode. Non-audio modes (video,
    // avatar, image) fall back to 5s on first visit. Audio mode's
    // durationSeconds gets overridden by loadModelOptions when it sees
    // audio_only && duration_slider, so the snapshot value is mostly
    // ignored there — it's still saved for symmetry.
    const restoredDuration = restoredSnapshot && typeof restoredSnapshot.durationSeconds === 'number'
      ? restoredSnapshot.durationSeconds as number
      : 5
    // Strip filmGrain + durationSeconds keys before applying — they don't belong in params
    const restoredParams = _restoreModeParams(restoredSnapshot)
    // Restore saved prompt for target mode (or empty for first visit)
    const restoredPrompt = savedPrompts[mode] ?? ''
    const restoredImageWorkflow = _normalizeStudioImageWorkflow(
      restoredParams._studio_image_workflow,
    ) ?? get().studioImageWorkflow
    if (mode === 'image' && prevMode !== 'image' && restoredImageWorkflow === 'image_edit') {
      useStudioImageEdit.getState().setShowGallery(true)
    }
    const restoredVideoModel = get().models.find(model => model.model_type === newModelType)
    const restoredVideoWorkflow = _normalizeStudioVideoWorkflow(
      restoredParams._studio_video_workflow,
      restoredVideoModel,
    ) ?? get().studioVideoWorkflow

    set(() => ({
      generationMode: mode,
      selectedModelPerMode: savedModels,
      savedLoraPerMode: savedLoras,
      savedParamsPerMode: savedParams,
      savedPromptPerMode: savedPrompts,
      // Default to Auto resolution + aspect in image mode (matches reference image)
      ...(mode === 'image' ? { resolutionPreset: 'auto' as ResolutionPreset, aspectRatio: 'auto' as AspectRatio } : {}),
      ...(mode === 'image' ? { studioImageWorkflow: restoredImageWorkflow } : {}),
      ...(mode === 'video' ? { studioVideoWorkflow: restoredVideoWorkflow } : {}),
      ...restoredFilmGrain,
      durationSeconds: restoredDuration,
      // Build params from defaults + restored snapshot. We deliberately
      // do NOT spread `...s.params` here — that's the line that caused
      // every previous-mode field to leak into the new mode. Starting
      // from defaults ensures only the restored snapshot's fields (the
      // user's actual choices in this mode, or nothing on first visit)
      // are present. Then layer model_type / prompt / LoRAs from their
      // separate stores on top, plus the special image_mode logic.
      params: {
        ...defaultParams,
        ...(mode === 'audio' ? loadSpeechWriterPreferences() : {}),
        ...restoredParams,
        // Sol / First Block are durable Video preferences, not project
        // inputs. Reapply them when returning from Audio/Image after a
        // restart even though general Advanced state starts clean.
        ...(mode === 'video'
          ? clearPikaFlexCacheSettings(newModelType, { ...get().h3OptimizationPreferences })
          : {}),
        model_type: newModelType,
        prompt: restoredPrompt,
        image_mode: mode === 'image'
          ? (restoredImageWorkflow === 'inpaint' || restoredImageWorkflow === 'outpaint' ? 2 : 1)
          : restoredVideoWorkflow === 'titles' ? 0 : (restoredParams.image_mode ?? 0),
        ...(mode === 'image' ? { _studio_image_workflow: restoredImageWorkflow } : {}),
        ...(mode === 'video' ? { _studio_video_workflow: restoredVideoWorkflow } : {}),
        activated_loras: sameModel ? restoredLora.activated_loras : [],
        loras_multipliers: sameModel ? restoredLora.loras_multipliers : '',
      },
      h3WindowPlan: null,
      loraWeights: sameModel ? restoredLora.loraWeights : {},
      availableLoras: sameModel ? restoredLora.availableLoras : [],
    }))
    if (newModelType && !sfxModelTypes.has(newModelType)) {
      if (!sameModel) {
        get().loadLoras(newModelType)
      }
      get().loadModelOptions(newModelType)
      // Mode switch counts as a model selection too — apply the new
      // model's defaults so numeric primaries (steps, CFG, flow_shift,
      // sample_solver) match what that model expects rather than what
      // the previous mode's model was using. See _applyModelDefaults
      // for the field list and rationale.
      _applyModelDefaults(get, set, newModelType)
    }
    if (
      mode === 'video'
      && ['frames', 'references', 'avatar'].includes(get().studioVideoWorkflow)
    ) {
      get().setStudioVideoCreateRoute(get().studioVideoCreateRoute)
    }
    // Persist to localStorage
    _saveSettings({
      generationMode: mode,
      selectedModelPerMode: savedModels,
      savedParamsPerMode: savedParams,
      savedLoraPerMode: savedLoras,
      savedPromptPerMode: savedPrompts,
    }, get().loraIdByFilename)
    _persistStickyStudioPreferences(get())
  },

  params: { ...defaultParams, ...loadSpeechWriterPreferences() },
  setParam: (key, value) => {
    // Per-sub-mode isolation: remember the outgoing sub-mode BEFORE the
    // param write flips image_mode (see videoSubModeStash).
    const prevImageMode = key === 'image_mode' ? ((get().params.image_mode as number) ?? 0) : null
    const invalidatesH3Plan = [
      'prompt', 'model_type', 'resolution', 'image_start', 'image_end',
      'image_mode', 'image_refs', 'frames_positions', 'video_prompt_type',
      'minimax_h3_camera_coverage',
      'minimax_h3_multi_window',
      'minimax_h3_reference_sequence', 'minimax_h3_references',
      'minimax_h3_sequence_prompt_mode',
      'minimax_h3_sequence_continuity',
      'minimax_h3_sequence_clip_frames',
      'minimax_h3_sequence_memory_override',
      'minimax_h3_extended_duration',
      'source_audio_transcript_in_prompt',
      'source_audio_transcript_for_enhancement',
      'audio_guide', 'audio_prompt_type', 'audio_frame_offset',
    ].includes(String(key))
    set(s => {
      const nextParams = { ...s.params, [key]: value }
      if (key === 'audio_guide' && value !== s.params.audio_guide) {
        nextParams.audio_frame_offset = 0
      }
      if (key === 'video_guide' && value !== s.params.video_guide) {
        // Loaded clip settings may seek into a shared control source. A new
        // source begins at zero; retaining that hidden origin skips its head.
        nextParams.video_frame_offset = 0
      }
      if (key === 'video_guide' && value !== s.params.video_guide) {
        Object.assign(nextParams, {_viggle_source_seconds: undefined, _viggle_trim_start: undefined,
          _viggle_source_info: undefined,
          _viggle_trim_end: undefined, _viggle_frame_seconds: 0,
          _viggle_prepared: undefined, _viggle_edited_frame: undefined,
          ...(s.params.viggle_character ? {viggle_character: {...s.params.viggle_character, frame_seconds: 0}} : {})})
      }
      if (key === 'prompt') {
        if (value !== s.params.prompt) delete nextParams._prompt_enhancement
        delete nextParams._h3_original_prompt
        const editedLines = typeof value === 'string'
          ? value.replace(/\r\n?/g, '\n').split('\n').map(line => line.trim()).filter(Boolean)
          : []
        const reviewedLtxPlan = (
          s.modelOptions?.multi_window_sequence_controls === true
          && s.params.ltx_multi_window === true
          && s.params.ltx_window_prompt_mode !== 'manual'
          && Array.isArray(s.params.ltx_window_prompts)
          && editedLines.length === s.params.ltx_window_prompts.length
        )
        if (reviewedLtxPlan) {
          nextParams.ltx_window_prompts = editedLines
        } else {
          delete nextParams._ltx_original_prompt
          delete nextParams.ltx_window_prompts
        }
      }
      if (key === 'model_type' && s.generationMode === 'image' && value !== s.params.model_type) {
        delete nextParams._prompt_enhancement
      }
      if (
        key === 'ltx_multi_window'
        || key === 'ltx_window_prompt_mode'
        || key === 'model_type'
      ) {
        delete nextParams._ltx_original_prompt
        delete nextParams.ltx_window_prompts
      }
      if (
        (key === 'source_audio_transcript_in_prompt' || key === 'source_audio_transcript_for_enhancement'
          || ((key === 'audio_guide' || key === 'audio_prompt_type' || key === 'audio_frame_offset')
            && s.params.source_audio_transcript_for_enhancement === true))
        && Array.isArray(nextParams.ltx_window_prompts)
      ) {
        const originalSource = nextParams._ltx_original_prompt
        if (typeof originalSource === 'string' && originalSource.trim()
          && nextParams.prompt === nextParams.ltx_window_prompts.join('\n')) {
          // A transcript choice changes the prompt context. Drop the derived
          // window draft and return to its untouched source idea so the next
          // Enhance uses the new setting without losing that source.
          nextParams.prompt = originalSource
          delete nextParams._prompt_enhancement
        }
        delete nextParams.ltx_window_prompts
      }
      return {
        params: nextParams,
        ...((key === 'model_type' || key === 'resolution') && value !== s.params[key]
          ? { restoredWindowSelectionKey: null } : {}),
        ...(invalidatesH3Plan ? { h3WindowPlan: null } : {}),
        ...(invalidatesH3Plan ? { promptEnhanceError: null } : {}),
      }
    })
    // Auto-parse speaker names from prompt whenever audio mode has at least
    // one voice slot. Previously gated on audio_prompt_type.includes('B')
    // (multi-voice only), but the user expects single-voice ("Peter: hello")
    // to populate voice slot 1 too. Voice-count gate covers both cases —
    // ttsVoiceCount > 0 means at least one voice clone is active.
    if (key === 'prompt' && typeof value === 'string' && get().generationMode === 'audio' && get().ttsVoiceCount > 0) {
      get()._autoParseSpkeakerNames(value)
    }
    if (key === '_speech_writer_instructions' || key === '_speech_writer_target_minutes') {
      saveSpeechWriterPreferences(get().params)
    }
    // Handle sub-mode transitions (Frames / Multi-Shot / Extend / Blend)
    if (key === 'image_mode') {
      // Each Studio Video sub-mode is an ISOLATED working set: stash the
      // outgoing sub-mode's full state (prompt, input tiles, settings)
      // and bring back the incoming one. A sub-mode visited for the
      // first time keeps the generic settings but starts with blank
      // inputs — so Extend opens clean while the Frames setup (injected
      // keyframes and all) survives the round-trip untouched.
      const s1 = get()
      if (s1.generationMode === 'video' && typeof value === 'number' && prevImageMode !== null && value !== prevImageMode) {
        const stash = { ...s1.videoSubModeStash, [prevImageMode]: captureVideoSubModeStash(s1) }
        const saved = stash[value]
        if (saved) {
          set({
            videoSubModeStash: stash,
            // Model + LoRA selection stay shared across sub-modes — keep
            // the live values, restore everything else.
            params: {
              ...saved.params,
              image_mode: value,
              model_type: s1.params.model_type,
              activated_loras: s1.params.activated_loras,
              loras_multipliers: s1.params.loras_multipliers,
            },
            startImage: saved.startImage,
            endImage: saved.endImage,
            continueVideo: saved.continueVideo,
            continueVideoPath: saved.continueVideoPath,
            continueVideoUrl: saved.continueVideoUrl,
            continueVideoDuration: saved.continueVideoDuration,
            audioGuideFilename: saved.audioGuideFilename,
            imageRefs: saved.imageRefs,
            imageRefType: saved.imageRefType,
            removeBackgroundRefs: saved.removeBackgroundRefs,
            durationSeconds: saved.durationSeconds,
            slidingWindowSeconds: saved.slidingWindowSeconds,
            slidingWindowOverlap: saved.slidingWindowOverlap,
            clips: saved.clips,
            singlePromptMode: saved.singlePromptMode,
          })
        } else {
          set(s => ({
            videoSubModeStash: stash,
            params: { ...s.params, ...BLANK_VIDEO_INPUT_PARAMS },
            startImage: null,
            endImage: null,
            continueVideo: null,
            continueVideoPath: '',
            continueVideoUrl: '',
            continueVideoDuration: 0,
            audioGuideFilename: null,
            imageRefs: [],
            imageRefType: '',
            removeBackgroundRefs: false,
            // durationSeconds + sliding window intentionally carry over:
            // they're settings, not inputs — they diverge per sub-mode
            // only after the user changes them there.
          }))
        }
      }
      // Multi-clip transitions (after the stash swap so syncClipCount
      // sees the restored duration/params).
      if (value === 2) {
        get().syncClipCount()
      } else {
        set({ clips: [], singlePromptMode: false })
      }
    }
    // Snapshot the changed param into the current mode's IN-MEMORY
    // record so it survives a mode switch + return within this session.
    // Skip keys that are tracked in their own per-mode structures
    // (model_type, prompt, LoRA fields) to avoid double-bookkeeping.
    // Everything else — repeat_generation, negative_prompt,
    // num_inference_steps, video_prompt_type, video_guide, image_refs,
    // frames_positions, MMAudio_*, etc. — gets snapshotted here.
    //
    // The complete snapshot is not restored after a page refresh: the
    // working state (prompt, seed, LoRA selection, other Advanced values)
    // from the model's defaults. v1.2.0 persisted every edit across
    // refreshes and users found the stale text/seeds surprising —
    // in-session mode-switch persistence is the wanted behavior,
    // refresh is a clean slate except for explicit sticky preferences such
    // as per-model step counts (see loadModels).
    if (key !== 'model_type' && key !== 'prompt' && key !== 'activated_loras' && key !== 'loras_multipliers') {
      const s = get()
      const mode = s.generationMode
      const paramsSnapshot = _snapshotModeParams(s.params)
      const updatedSavedParams = {
        ...s.savedParamsPerMode,
        [mode]: {
          ...paramsSnapshot,
          filmGrainIntensity: s.filmGrainIntensity,
          filmGrainSaturation: s.filmGrainSaturation,
        },
      }
      set({ savedParamsPerMode: updatedSavedParams })
    }
    if (key === 'num_inference_steps') _rememberInferenceSteps(get, set, get().params.model_type, value)
    if (key === 'custom_settings') _rememberKreaIdentitySettings(get, set, get().params.model_type, value)
    if (
      key === 'minimax_h3_references'
      || key === 'image_start'
      || key === 'image_end'
      || key === 'image_refs'
      || key === 'frames_positions'
      || key === 'audio_guide'
      || key === 'audio_prompt_type'
    ) {
      get().reconcileStudioVideoCreateRoute('Inputs changed')
    }
    if (
      key === 'override_attention'
      || key === 'skip_steps_cache_type'
      || key === 'skip_steps_multiplier'
      || key === 'skip_steps_start_step_perc'
    ) {
      set(s => ({
        h3OptimizationPreferences: {
          ...s.h3OptimizationPreferences,
          ...(key === 'override_attention' ? {
            override_attention: (
              value === 'sol' || value === 'sla' || value === 'veda' || value === 'sdpa' || value === 'sage2'
                ? value
                : ''
            ) as '' | 'sol' | 'sla' | 'veda' | 'sdpa' | 'sage2',
          } : {}),
          ...(key === 'skip_steps_cache_type' ? {
            skip_steps_cache_type: value === 'first_block' ? 'first_block' as const : '' as const,
          } : {}),
          ...(key === 'skip_steps_multiplier' && typeof value === 'number' ? {
            skip_steps_multiplier: value,
          } : {}),
          ...(key === 'skip_steps_start_step_perc' && typeof value === 'number' ? {
            skip_steps_start_step_perc: value,
          } : {}),
        },
      }))
      _persistStickyStudioPreferences(get())
    }
  },
  setParams: (partial) => {
    set(s => ({
      params: { ...s.params, ...partial },
      ...((partial.model_type != null && partial.model_type !== s.params.model_type)
        || (partial.resolution != null && partial.resolution !== s.params.resolution)
        ? { restoredWindowSelectionKey: null } : {}),
    }))
  },

  settingsOpen: false,
  toggleSettings: () => set(s => ({ settingsOpen: !s.settingsOpen })),
  setSettingsOpen: (open) => set({ settingsOpen: open }),
  sidebarOpen: false,
  toggleSidebar: () => set(s => ({ sidebarOpen: !s.sidebarOpen })),
  setSidebarOpen: (open) => set({ sidebarOpen: open }),

  // Theme — initial value reads from localStorage (with legacy
  // single-theme migration) so it matches what the inline script in
  // index.html applied to <html>. The setters write to the DOM and
  // localStorage via applyThemePrefs, which also installs the OS
  // scheme listener that makes 'auto' live-switch.
  themePrefs: getStoredPrefs(),
  setThemeMode: (mode) => {
    const prefs = { ...get().themePrefs, mode }
    applyThemePrefs(prefs)
    set({ themePrefs: prefs })
  },
  setThemeFamily: (family) => {
    const prefs = { ...get().themePrefs, family }
    applyThemePrefs(prefs)
    set({ themePrefs: prefs })
  },

  // CivitAI LoRA Browser
  // Director Pipeline Dashboard
  retakeDialogOpen: false,
  retakeSourceFile: null,
  openRetakeDialog: (filename, workspace, path) => set({ retakeDialogOpen: true, retakeSourceFile: filename, retakeSourceWorkspace: workspace, retakeSourcePath: path }),
  closeRetakeDialog: () => set({ retakeDialogOpen: false, retakeSourceFile: null }),

  dashboardOpen: false,
  dashboardPipelineList: [],
  dashboardSelectedPipeline: null,
  dashboardLoading: false,
  directorQueue: null,
  directorQueueLoading: false,
  directorQueueEditingEntryId: null,
  setDashboardOpen: (open) => {
    set({ dashboardOpen: open })
    if (open) {
      get().loadPipelineList()
      const selected = get().dashboardSelectedPipeline
      if (selected) get().loadSavedPipeline(selected.pipeline_id)
    }
  },
  loadPipelineList: async () => {
    const loadToken = ++_dashboardPipelineListLoadToken
    try {
      const { pipelines } = await api.fetchPipelineList()
      if (loadToken !== _dashboardPipelineListLoadToken) return
      set({ dashboardPipelineList: pipelines })

      // Studio jobs already reconnect after a browser reload; Director used
      // to lose its only in-memory pipelineId and therefore hid both the
      // gallery progress card and the live chat even though the server worker
      // kept running. Discover the newest genuinely live pipeline once per
      // page boot. This is deliberately non-focusing: refresh restores live
      // progress without yanking a user out of Studio or Editor, while the
      // explicit Resume action below opens the original Director chat.
      if (!_directorPipelineReconnectAttempted) {
        _directorPipelineReconnectAttempted = true
        const active = pipelines.find(item => DIRECTOR_PIPELINE_ACTIVE.has(item.status))
        if (active && !get().pipelineId) {
          void get().reattachDirectorPipeline(active.id, false)
        }
      }

      // The repair worker belongs to the server, so a browser reload must
      // rediscover active operations and resume UI polling without requiring
      // the Dashboard to be opened first. Keep discovery separate from the
      // selected pipeline so bootstrapping never opens or changes the overlay.
      for (const item of pipelines) {
        if (!item.repair_status || !DIRECTOR_REPAIR_ACTIVE.has(item.repair_status)) continue
        if (_directorRepairPolls.has(item.id) || _directorRepairDiscoveries.has(item.id)) continue

        const discovery = {}
        _directorRepairDiscoveries.set(item.id, discovery)
        void api.fetchSavedPipeline(item.id).then(pipeline => {
          if (_directorRepairDiscoveries.get(item.id) !== discovery) return
          if (_directorRepairPolls.has(item.id)) return

          const repair = pipeline.repair
          if (_repairNeedsPolling(repair)) {
            get().pollPipelineRepair(item.id, repair!.operation_id)
            return
          }

          // The operation may have finished between the list and detail
          // requests. Reflect that terminal state and refresh newly-created
          // media instead of waiting for another Dashboard visit.
          set(s => ({
            dashboardPipelineList: s.dashboardPipelineList.map(entry =>
              entry.id === item.id
                ? { ...entry, repair_status: repair?.status || null }
                : entry),
          }))
          void get().loadOutputs()
        }).catch(e => {
          console.warn(`Failed to reconnect Director repair for ${item.id}:`, e)
        }).finally(() => {
          if (_directorRepairDiscoveries.get(item.id) === discovery) {
            _directorRepairDiscoveries.delete(item.id)
          }
        })
      }
    } catch (e) {
      if (loadToken !== _dashboardPipelineListLoadToken) return
      console.error('Failed to load pipeline list:', e)
    }
  },
  loadSavedPipeline: async (pid) => {
    const loadToken = ++_dashboardPipelineLoadToken
    set({ dashboardLoading: true })
    try {
      const pipeline = await api.fetchSavedPipeline(pid)
      if (loadToken !== _dashboardPipelineLoadToken) return
      set({ dashboardSelectedPipeline: pipeline, dashboardLoading: false })
      if (_repairNeedsPolling(pipeline.repair)) {
        get().pollPipelineRepair(pid, pipeline.repair!.operation_id)
      }
    } catch (e) {
      if (loadToken !== _dashboardPipelineLoadToken) return
      console.error('Failed to load pipeline:', e)
      set({ dashboardLoading: false })
    }
  },
  deletePipeline: async (pid) => {
    // Clear the selection AND drop the pid from the list in the same
    // update: the dashboard's auto-load effect selects pipelineList[0]
    // whenever selection is null, so a stale list would immediately
    // re-fetch the pipeline being deleted (re-mounting its <img>/<video>
    // elements and re-locking the files on Windows).
    _dashboardPipelineLoadToken += 1
    _dashboardPipelineListLoadToken += 1
    set(s => ({
      dashboardSelectedPipeline: null,
      dashboardPipelineList: s.dashboardPipelineList.filter(p => p.id !== pid),
    }))
    await api.deletePipeline(pid)
    await get().loadPipelineList()
    // Pipeline media were gallery items too — refresh the feed.
    get().loadOutputs()
    get().loadWorkspaces()
  },
  tagClip: async (pid, clipIndex, tag) => {
    try {
      await api.tagPipelineClip(pid, clipIndex, tag)
      // Update local state
      set(s => {
        if (!s.dashboardSelectedPipeline || s.dashboardSelectedPipeline.pipeline_id !== pid) return {}
        const clips = [...s.dashboardSelectedPipeline.clips]
        if (clipIndex < clips.length) {
          clips[clipIndex] = { ...clips[clipIndex], tag: tag as 'good' | 'needs_work' | null }
        }
        return { dashboardSelectedPipeline: { ...s.dashboardSelectedPipeline, clips } }
      })
    } catch (e) {
      console.error('Failed to tag clip:', e)
    }
  },
  startPipelineRepair: async (pid: string) => {
    const { repair } = await api.startPipelineRepair(pid)
    set(s => {
      const dashboardPipelineList = s.dashboardPipelineList.map(item =>
        item.id === pid ? { ...item, repair_status: repair.status } : item)
      if (!s.dashboardSelectedPipeline || s.dashboardSelectedPipeline.pipeline_id !== pid) {
        return { dashboardPipelineList }
      }
      return {
        dashboardPipelineList,
        dashboardSelectedPipeline: {
          ...s.dashboardSelectedPipeline,
          repair,
        },
      }
    })
    get().pollPipelineRepair(pid, repair.operation_id)
    return repair
  },
  cancelPipelineRepair: async (pid: string) => {
    const { repair } = await api.cancelPipelineRepair(pid)
    set(s => {
      const dashboardPipelineList = s.dashboardPipelineList.map(item =>
        item.id === pid ? { ...item, repair_status: repair.status } : item)
      if (!s.dashboardSelectedPipeline || s.dashboardSelectedPipeline.pipeline_id !== pid) {
        return { dashboardPipelineList }
      }
      return {
        dashboardPipelineList,
        dashboardSelectedPipeline: {
          ...s.dashboardSelectedPipeline,
          repair,
        },
      }
    })
    get().pollPipelineRepair(pid, repair.operation_id)
    return repair
  },
  pollPipelineRepair: (pid: string, operationId: string) => {
    const existing = _directorRepairPolls.get(pid)
    if (existing?.operationId === operationId) return
    if (existing) _stopDirectorRepairPoll(pid)

    const poll: DirectorRepairPoll = { operationId, timer: null }
    _directorRepairPolls.set(pid, poll)

    const tick = async () => {
      if (_directorRepairPolls.get(pid) !== poll) return
      poll.timer = null
      try {
        const pipeline = await api.fetchSavedPipeline(pid)
        if (_directorRepairPolls.get(pid) !== poll) return

        const repair = pipeline.repair
        set(s => {
          const dashboardPipelineList = s.dashboardPipelineList.map(item =>
            item.id === pid ? { ...item, repair_status: repair?.status || null } : item)
          if (!s.dashboardSelectedPipeline || s.dashboardSelectedPipeline.pipeline_id !== pid) {
            return { dashboardPipelineList }
          }
          return { dashboardPipelineList, dashboardSelectedPipeline: pipeline }
        })

        if (repair?.operation_id !== operationId) {
          _stopDirectorRepairPoll(pid)
          if (_repairNeedsPolling(repair)) {
            get().pollPipelineRepair(pid, repair!.operation_id)
          } else {
            void get().loadPipelineList()
            void get().loadOutputs()
          }
          return
        }
        if (!_repairNeedsPolling(repair)) {
          _stopDirectorRepairPoll(pid)
          void get().loadPipelineList()
          void get().loadOutputs()
          return
        }
      } catch (e) {
        console.warn(`Director repair poll failed for ${pid}; retrying:`, e)
      }

      if (_directorRepairPolls.get(pid) === poll) {
        poll.timer = window.setTimeout(tick, DIRECTOR_REPAIR_POLL_MS)
      }
    }

    void tick()
  },
  rerunClipImage: async (pid: string, clipIndex: number, prompt?: string) => {
    set({ dashboardLoading: true })
    try {
      const result = await api.rerunClipImage(pid, clipIndex, prompt)
      // Refresh the pipeline to get updated state
      const pipeline = await api.fetchSavedPipeline(pid)
      set({ dashboardSelectedPipeline: pipeline, dashboardLoading: false })
      // New files land in the outputs folder — refresh the gallery without
      // disturbing its current selected identity.
      await get().refreshOutputs()
      return result
    } catch (e) {
      console.error('Re-run image failed:', e)
      set({ dashboardLoading: false })
      throw e
    }
  },
  rerunClipVideo: async (pid: string, clipIndex: number, prompt?: string) => {
    set({ dashboardLoading: true })
    try {
      const result = await api.rerunClipVideo(pid, clipIndex, prompt)
      const pipeline = await api.fetchSavedPipeline(pid)
      set({ dashboardSelectedPipeline: pipeline, dashboardLoading: false })
      // A rerun creates a new independently browsable take. Preserve the
      // selected gallery identity and refresh the expanded group members.
      await get().refreshOutputs()
      await get().refreshDirectorGalleryGroups(pid)
      return result
    } catch (e) {
      console.error('Re-run video failed:', e)
      set({ dashboardLoading: false })
      throw e
    }
  },
  rejoinPipelineClips: async (pid: string) => {
    set({ dashboardLoading: true })
    try {
      const result = await api.rejoinPipeline(pid)
      const pipeline = await api.fetchSavedPipeline(pid)
      set({ dashboardSelectedPipeline: pipeline, dashboardLoading: false })
      // New files (rerun clip / rejoin video) land in the outputs folder —
      // refresh the gallery so they appear without a browser reload.
      await get().refreshOutputs()
      await get().refreshDirectorGalleryGroups(pid)
      return result
    } catch (e) {
      console.error('Rejoin failed:', e)
      set({ dashboardLoading: false })
      throw e
    }
  },
  resumePipeline: async (pid: string) => {
    // Kick the crashed pipeline back into running server-side, then restore
    // the exact Director project and reconnect its live progress. Previously
    // this only closed the Dashboard, leaving the user in the gallery with no
    // route back to the original Director chat.
    await api.resumePipeline(pid)
    await get().reattachDirectorPipeline(pid, true)
  },
  reattachDirectorPipeline: async (pid: string, focusDirector = false) => {
    const attachToken = ++_directorPipelineAttachToken
    const status = await api.fetchPipelineStatus(pid)
    if (attachToken !== _directorPipelineAttachToken) return

    const active = DIRECTOR_PIPELINE_ACTIVE.has(status.status)
    set(state => ({
      ...(focusDirector ? {
        sidebarMode: 'director' as const,
        sidebarOpen: true,
        dashboardOpen: false,
      } : {}),
      pipelineId: pid,
      pipelineStatus: status,
      pipelinePolling: active,
      directorStep: _directorStepForPipelineStatus(status, state.directorStep),
      directorLoading: status.status === 'running',
      directorLoadingMessage: status.progress?.message || null,
      directorError: status.status === 'failed' || status.status === 'cancelled'
        ? status.error || 'Pipeline stopped'
        : null,
    }))

    // Start live polling immediately so a large long-form checkpoint cannot
    // delay visible progress while its editable Director snapshot is loaded.
    if (active) get().pollPipelineStatus()

    try {
      const pipeline = await api.fetchSavedPipeline(pid)
      const restore = await _buildDirectorRestorePatch(pipeline)
      if (attachToken !== _directorPipelineAttachToken) return
      const params = _record(pipeline._params_snapshot)
      const imageParams = _record(pipeline.image_params || params.image_params)
      const videoParams = _record(pipeline.video_params || params.video_params)
      const imageLoras = _record(pipeline.image_loras || params.image_loras)
      const videoLoras = _record(pipeline.video_loras || params.video_loras)
      const imageModel = pipeline.image_model || String(params.image_model || '')
      const videoModel = pipeline.video_model || String(params.video_model || '')
      set(state => {
        const liveStatus = state.pipelineStatus?.id === pid
          ? state.pipelineStatus
          : status
        return {
          ...restore,
          // A background refresh reconnect must not change the app mode the
          // user is viewing. Explicit Resume does focus Director and opens its
          // chat, matching the action's intent.
          ...(!focusDirector ? {
            sidebarMode: state.sidebarMode,
            sidebarOpen: state.sidebarOpen,
            dashboardOpen: state.dashboardOpen,
          } : {
            sidebarMode: 'director' as const,
            sidebarOpen: true,
            dashboardOpen: false,
          }),
          pipelineId: pid,
          pipelineStatus: liveStatus,
          pipelinePolling: DIRECTOR_PIPELINE_ACTIVE.has(liveStatus.status),
          directorStep: _directorStepForPipelineStatus(
            liveStatus,
            (restore.directorStep || state.directorStep) as AppState['directorStep'],
          ),
          directorLoading: liveStatus.status === 'running',
          directorLoadingMessage: liveStatus.progress?.message || null,
          directorError: liveStatus.status === 'failed' || liveStatus.status === 'cancelled'
            ? liveStatus.error || 'Pipeline stopped'
            : null,
          dashboardSelectedPipeline: pipeline,
          selectedModelPerMode: {
            ...state.selectedModelPerMode,
            ...(imageModel ? { image: imageModel } : {}),
            ...(videoModel ? { video: videoModel } : {}),
          },
          savedParamsPerMode: {
            ...state.savedParamsPerMode,
            ...(imageModel ? { image: { ...imageParams, model_type: imageModel } } : {}),
            ...(videoModel ? { video: { ...videoParams, model_type: videoModel } } : {}),
          },
          savedLoraPerMode: {
            ...state.savedLoraPerMode,
            ...(imageModel ? { image: _directorLoraState(imageLoras) } : {}),
            ...(videoModel ? { video: _directorLoraState(videoLoras) } : {}),
          },
        }
      })
      if (videoModel) {
        await get().loadModelOptions(videoModel)
        void get().loadLoras(videoModel)
      }
    } catch (error) {
      // The live status connection is still useful even if an old/corrupt
      // editable snapshot cannot be reconstructed. Never hide a running job.
      console.warn(`Reconnected Director pipeline ${pid}, but could not restore its editor snapshot:`, error)
    }
  },
  loadDirectorQueue: async () => {
    try {
      const queue = await api.fetchDirectorQueue()
      set({ directorQueue: queue, directorQueueLoading: false })
    } catch (e) {
      console.warn('Failed to load Director queue:', e)
      set({ directorQueueLoading: false })
    }
  },
  loadDirectorQueueEntry: async (entryId: string) => {
    set({ directorQueueLoading: true })
    try {
      const entry = await api.fetchDirectorQueueEntry(entryId)
      if (entry.pipeline_id && ['completed', 'failed', 'cancelled'].includes(entry.status)) {
        await get().loadDirectorFromPipeline(entry.pipeline_id)
        set({ directorQueueLoading: false })
        return
      }
      const params = entry.params
      const plans = Array.isArray(params.prepared_clip_plans)
        ? params.prepared_clip_plans as ClipPlan[] : []
      const timeline = Array.isArray(params.prepared_planned_clips)
        ? params.prepared_planned_clips as PlannedClip[] : []
      const draftPipeline: SavedPipelineState = {
        version: 2,
        pipeline_id: String(params._director_parent_pipeline_id || `queue-${entry.id}`),
        project_id: String(params._director_project_id || `queue-${entry.id}`),
        parent_pipeline_id: typeof params._director_parent_pipeline_id === 'string'
          ? params._director_parent_pipeline_id : null,
        queue_entry_id: entry.id,
        created_at: entry.created_at,
        completed_at: null,
        status: entry.status,
        pipeline_type: String(params.pipeline_type || entry.pipeline_type || 'music_video'),
        scene_description: String(params.scene_description || entry.scene_description || ''),
        reference_image_path: typeof params.reference_image_path === 'string'
          ? params.reference_image_path : null,
        character_ref_paths: _stringArray(params.character_ref_paths),
        location_ref_paths: _stringArray(params.location_ref_paths),
        auto_mode: Boolean(_record(params.director_ui_snapshot).directorAutoMode ?? true),
        seamless: Boolean(params.seamless),
        image_model: String(params.image_model || entry.image_model || ''),
        video_model: String(params.video_model || entry.video_model || ''),
        shot_image_guidance: (params.shot_image_guidance || 'auto') as DirectorShotImageGuidance,
        image_loras: _record(params.image_loras),
        video_loras: _record(params.video_loras),
        image_params: _record(params.image_params),
        video_params: _record(params.video_params),
        director_resolution_preset: params.director_resolution_preset as ResolutionPreset,
        director_aspect_ratio: params.director_aspect_ratio as AspectRatio,
        director_ui_snapshot: _record(params.director_ui_snapshot),
        asset_manifest: _record(params._director_asset_manifest),
        llm_log: null,
        clips: plans.map((plan, index) => ({
          index,
          planned_clip: timeline[index] || null,
          image_prompt: plan.image_prompt || '',
          video_prompt: plan.video_prompt || '',
          keyframe_prompts: [],
          window_prompts: [],
          window_count: 1,
          image_prompt_pre_polish: null,
          video_prompt_pre_polish: null,
          window_prompts_pre_polish: null,
          keyframe_prompts_pre_polish: null,
          start_image_filename: _stringArray(params.prepared_clip_image_paths)[index] || null,
          keyframe_filenames: [],
          video_filename: null,
          tag: null,
          image_gen_time_sec: null,
          video_gen_time_sec: null,
        })),
        output_files: [],
        total_time_sec: null,
        _params_snapshot: params,
      }
      const restore = await _buildDirectorRestorePatch(draftPipeline, params)
      const imageModel = draftPipeline.image_model
      const videoModel = draftPipeline.video_model
      set(s => ({
        ...restore,
        directorSourcePipelineId: typeof params._director_parent_pipeline_id === 'string'
          ? params._director_parent_pipeline_id : null,
        directorProjectId: typeof params._director_project_id === 'string'
          ? params._director_project_id : null,
        directorQueueEditingEntryId: entry.id,
        directorQueueLoading: false,
        selectedModelPerMode: {
          ...s.selectedModelPerMode,
          ...(imageModel ? { image: imageModel } : {}),
          ...(videoModel ? { video: videoModel } : {}),
        },
        savedParamsPerMode: {
          ...s.savedParamsPerMode,
          ...(imageModel ? { image: { ..._record(params.image_params), model_type: imageModel } } : {}),
          ...(videoModel ? { video: { ..._record(params.video_params), model_type: videoModel } } : {}),
        },
        savedLoraPerMode: {
          ...s.savedLoraPerMode,
          ...(imageModel ? { image: _directorLoraState(params.image_loras) } : {}),
          ...(videoModel ? { video: _directorLoraState(params.video_loras) } : {}),
        },
      }))
      if (videoModel) await get().loadModelOptions(videoModel)
    } catch (e) {
      set({
        directorQueueLoading: false,
        directorError: e instanceof Error ? e.message : 'Failed to open queued project',
      })
    }
  },
  startDirectorQueue: async () => {
    set({ directorQueueLoading: true })
    try {
      const queue = await api.startDirectorQueue()
      set({
        directorQueue: queue,
        directorQueueLoading: false,
        // Starting freezes every queued snapshot. Further edits become a new
        // revision unless the user explicitly reopens a still-held entry.
        directorQueueEditingEntryId: null,
      })
    } catch (e) {
      set({
        directorQueueLoading: false,
        directorError: e instanceof Error ? e.message : 'Failed to start queue',
      })
    }
  },
  pauseDirectorQueue: async () => {
    set({ directorQueueLoading: true })
    try {
      const queue = await api.pauseDirectorQueue()
      set({ directorQueue: queue, directorQueueLoading: false })
    } catch (e) {
      set({
        directorQueueLoading: false,
        directorError: e instanceof Error ? e.message : 'Failed to pause queue',
      })
    }
  },
  removeDirectorQueueEntry: async (entryId: string, completedOnly = false) => {
    set({ directorQueueLoading: true })
    try {
      await api.deleteDirectorQueueEntry(entryId, completedOnly)
      if (get().directorQueueEditingEntryId === entryId) {
        set({ directorQueueEditingEntryId: null })
      }
      await get().loadDirectorQueue()
    } catch (e) {
      set({
        directorQueueLoading: false,
        directorError: e instanceof Error ? e.message : 'Failed to remove queued project',
      })
    }
  },
  moveDirectorQueueEntry: async (entryId: string, direction: number) => {
    const queue = get().directorQueue
    if (!queue) return
    const ids = queue.entries.map(entry => entry.id)
    const from = ids.indexOf(entryId)
    const to = from + direction
    if (from < 0 || to < 0 || to >= ids.length) return
    ;[ids[from], ids[to]] = [ids[to], ids[from]]
    set({ directorQueueLoading: true })
    try {
      const updated = await api.reorderDirectorQueue(ids)
      set({ directorQueue: updated, directorQueueLoading: false })
    } catch (e) {
      set({
        directorQueueLoading: false,
        directorError: e instanceof Error ? e.message : 'Failed to reorder Director queue',
      })
    }
  },
  queueCurrentDirectorPipeline: async () => {
    await get().startDirectorPipeline('queue')
  },

  // ── Recipes (one-click Studio presets) ────────────────────────────
  recipesOpen: false,
  setRecipesOpen: (open) => {
    set({ recipesOpen: open })
    if (open) get().loadRecipes()
  },
  recipes: [],
  recipesLoading: false,
  loadRecipes: async () => {
    set({ recipesLoading: true })
    try {
      const { recipes } = await api.fetchRecipes()
      set({ recipes, recipesLoading: false })
    } catch (e) {
      console.error('Failed to load recipes:', e)
      set({ recipes: [], recipesLoading: false })
    }
  },
  applyRecipe: async (id, promptOverride) => {
    // Applies a recipe like Load Settings applies a saved output: switch
    // model + generation mode, land the tuned params in the active Studio
    // working set, and PREPOPULATE the prompt (a real, editable value — not
    // placeholder text) so the user just tweaks the subject. Seed and repeat
    // reset so a recipe reproduces a look, not a specific frame.
    const recipe = await api.fetchRecipe(id)
    const { models } = get()
    const model = models.find(m => m.model_type === recipe.model_type)
    const mode = model ? getModelMode(recipe.model_type, model.family) : ((recipe.mode as GenerationMode) || 'video')

    const activated = (recipe.loras || []).map(l => l.filename)
    const multipliers = (recipe.loras || []).map(l => String(l.multiplier ?? '1.0')).join(' ')
    const loraWeights: Record<string, number[]> = {}
    for (const l of recipe.loras || []) {
      loraWeights[l.filename] = String(l.multiplier ?? '1.0').split(';').map(Number)
    }

    set(s => ({
      generationMode: mode,
      // NOTE: do NOT close the overlay here. The RecipesOverlay closes
      // itself on success, but keeps itself open when the recipe needs
      // LoRAs you don't have — so it can show the download prompt. Closing
      // here made that prompt dead code (recipe applied, LoRA missing, user
      // generated → cryptic "Loras missing" failure with no guidance).
      params: clearPikaFlexCacheSettings(recipe.model_type, {
        ...s.params,
        ...(recipe.params as Partial<GenerateParams>),
        model_type: recipe.model_type,
        prompt: promptOverride ?? recipe.prompt_example ?? '',
        activated_loras: activated,
        loras_multipliers: multipliers,
        seed: -1,
        repeat_generation: 1,
        // Recipes are look presets — land in the base Studio sub-mode
        // (Frames for video, image-output for image), not Extend/Blend.
        image_mode: mode === 'image' ? 1 : 0,
      }),
      loraWeights,
      availableLoras: [],
      selectedModelPerMode: { ...s.selectedModelPerMode, [mode]: recipe.model_type },
      h3WindowPlan: null,
    }))

    if (recipe.model_type) {
      get().loadModelOptions(recipe.model_type)
      // Derive duration from video_length if the recipe carried one.
      const vlen = (recipe.params as Record<string, unknown>)?.video_length
      const fps = model?.fps || 16
      if (typeof vlen === 'number' && vlen > 0) {
        set({ durationSeconds: Math.round((vlen / fps) * 10) / 10 })
      }
      // Await the LoRA list so we can report which recipe LoRAs are missing.
      await get().loadLoras(recipe.model_type)
    }

    const present = new Set(get().availableLoras.map(x => (x || '').replace(/\\/g, '/').split('/').pop() || ''))
    const missing = (recipe.loras || []).filter(l => !present.has(l.filename))
    return { missing }
  },
  saveRecipeFromOutput: async (outputName, name, description, nsfw, workspace) => {
    await api.saveRecipeFromOutput({ output_name: outputName, name, description, nsfw, workspace })
    if (get().recipesOpen) get().loadRecipes()
  },
  deleteRecipe: async (id) => {
    await api.deleteRecipe(id)
    set(s => ({ recipes: s.recipes.filter(r => r.id !== id) }))
  },
  downloadRecipeLora: async (lora, modelType) => {
    // Best-effort fetch of a recipe's LoRA from its CivitAI source. Portable
    // recipes carry a direct download_url in source_url; if it isn't a
    // CivitAI URL the backend rejects it and the UI falls back to the link.
    if (!lora.source_url) throw new Error('This recipe has no download source for that LoRA — install it manually.')
    const model = get().models.find(m => m.model_type === modelType)
    await api.startCivitAIDownload({
      download_url: lora.source_url,
      filename: lora.filename,
      version_name: lora.version_name,
      // architecture (not family) is what the backend's get_lora_dir keys on,
      // so the LoRA lands in the same per-model dir the model loads from.
      target_arch: (model?.architecture as string) || '',
      model_id: 0, version_id: 0, trained_words: [],
      model_name: lora.filename, images: [],
    })
    get().pollCivitAIDownloads()
  },
  loadDirectorFromPipeline: async (pid) => {
    // An explicit Open & Edit owns the Director UI. Prevent a slower startup
    // reconnection from replacing this project after its fetch completes.
    _directorPipelineAttachToken += 1
    _directorPipelinePollToken += 1
    try {
      const pipeline = await api.fetchSavedPipeline(pid)
      const restore = await _buildDirectorRestorePatch(pipeline)
      const params = _record(pipeline._params_snapshot)
      const imageParams = _record(pipeline.image_params || params.image_params)
      const videoParams = _record(pipeline.video_params || params.video_params)
      const imageLoras = _record(pipeline.image_loras || params.image_loras)
      const videoLoras = _record(pipeline.video_loras || params.video_loras)
      const imageModel = pipeline.image_model || String(params.image_model || '')
      const videoModel = pipeline.video_model || String(params.video_model || '')
      set(s => ({
        ...restore,
        pipelineId: null,
        pipelineStatus: null,
        pipelinePolling: false,
        directorQueueEditingEntryId: null,
        selectedModelPerMode: {
          ...s.selectedModelPerMode,
          ...(imageModel ? { image: imageModel } : {}),
          ...(videoModel ? { video: videoModel } : {}),
        },
        savedParamsPerMode: {
          ...s.savedParamsPerMode,
          ...(imageModel ? { image: { ...imageParams, model_type: imageModel } } : {}),
          ...(videoModel ? { video: { ...videoParams, model_type: videoModel } } : {}),
        },
        savedLoraPerMode: {
          ...s.savedLoraPerMode,
          ...(imageModel ? { image: _directorLoraState(imageLoras) } : {}),
          ...(videoModel ? { video: _directorLoraState(videoLoras) } : {}),
        },
      }))
      if (videoModel) {
        await get().loadModelOptions(videoModel)
        void get().loadLoras(videoModel)
      }
    } catch (e) {
      console.error('Failed to load Director pipeline:', e)
      set({ directorError: e instanceof Error ? e.message : 'Failed to open Director project' })
    }
  },

  loraBrowserOpen: false,
  loraBrowserArch: null,
  loraBrowserDefaultDir: null,
  setLoraBrowserDefaultDir: (dir) => set({ loraBrowserDefaultDir: dir }),
  setLoraBrowserOpen: (open, arch) => {
    _civitSearchSeq++
    _civitDetailSeq++
    if (open) {
      set({ loraBrowserOpen: true, loraBrowserArch: arch || null, civitSearchResults: [], civitSearchCursor: null, civitSelectedModel: null })
      // Adopt downloads started by URL imports, recipes, or another browser
      // session instead of assuming this store initiated every transfer.
      get().pollCivitAIDownloads()
    } else {
      set({ loraBrowserOpen: false })
      // Refresh LoRA list after closing (may have downloaded new ones)
      const modelType = get().params.model_type
      if (modelType) get().loadLoras(modelType)
    }
  },
  civitSearchResults: [],
  civitSearchCursor: null,
  civitSearchLoading: false,
  civitSearchError: null,
  civitSelectedModel: null,
  civitDownloads: [],

  searchCivitAI: async (params, append = false) => {
    const seq = ++_civitSearchSeq
    if (!append) _civitDetailSeq++
    set({
      civitSearchLoading: true, civitSearchError: null,
      ...(append ? {} : { civitSearchResults: [], civitSearchCursor: null, civitSelectedModel: null }),
    })
    try {
      const result = await api.searchCivitAI(params as Parameters<typeof api.searchCivitAI>[0])
      if (seq !== _civitSearchSeq) return
      if (append) {
        set(s => ({
          civitSearchResults: [...s.civitSearchResults, ...result.items],
          civitSearchCursor: result.metadata?.nextCursor || null,
          civitSearchLoading: false,
        }))
      } else {
        set({
          civitSearchResults: result.items,
          civitSearchCursor: result.metadata?.nextCursor || null,
          civitSearchLoading: false,
          civitSelectedModel: null,
        })
      }
    } catch (e) {
      if (seq !== _civitSearchSeq) return
      console.error('CivitAI search failed:', e)
      const msg = e instanceof Error ? e.message : 'CivitAI search failed'
      set({ civitSearchLoading: false, civitSearchError: msg })
    }
  },

  selectCivitAIModel: async (modelId) => {
    const seq = ++_civitDetailSeq
    try {
      const model = await api.fetchCivitAIModel(modelId)
      if (seq === _civitDetailSeq) set({ civitSelectedModel: model })
    } catch (e) {
      console.error('Failed to fetch model details:', e)
    }
  },

  clearCivitSelection: () => {
    _civitDetailSeq++
    set({ civitSelectedModel: null })
  },

  useCivitAIAssetInStudio: async (modelType, asset = {}) => {
    let model = get().models.find(item => item.model_type === modelType)
    if (!model) {
      await get().loadModels({ catalogOnly: true })
      model = get().models.find(item => item.model_type === modelType)
    }
    if (!model) throw new Error('The installed model is still being registered. Try again in a moment.')
    if (model.nsfw_only && !get().servicesConfig?.nsfw_mode) {
      throw new Error('This model requires Mature Mode.')
    }
    if (asset.adapter) {
      const { loras } = await api.fetchLoras(modelType)
      if (!loras.includes(asset.adapter)) {
        throw new Error('This adapter is unavailable in the selected model’s LoRA library.')
      }
    }
    const mode = getModelMode(modelType, model.family)
    get().setSidebarMode('studio')
    if (get().generationMode !== mode) get().setGenerationMode(mode)
    if (mode === 'audio') get().setAudioSubMode(isMusicModelType(modelType) ? 'music' : 'speech')
    if (mode === 'video' && (get().params.model_type !== modelType || get().studioVideoWorkflow === 'titles')) {
      get().setStudioVideoWorkflow(model.omni_reference ? 'references' : 'frames')
    }
    const scope = getModelVisibilityScope(get())
    const current = get()
    if (!isModelEnabledInScope(modelType, current.enabledModels, current.modelVisibilityOverrides, scope)) {
      current.setModelsEnabled([modelType], true, scope)
    }
    if (get().params.model_type !== modelType) get().selectModel(modelType)
    if (asset.adapter && !get().params.activated_loras.includes(asset.adapter)) get().toggleLora(asset.adapter)
    if (asset.artistId) {
      const custom = get().params.custom_settings || {}
      const artists = Array.isArray(custom.artist_loras) ? custom.artist_loras : []
      get().setMusicInstrumental(false)
      get().setParams({
        model_mode: 2,
        custom_settings: {
          ...custom, instrumental: false, abc: '',
          artist_loras: [...artists.filter(item => item.id !== asset.artistId), { id: asset.artistId, strength: 1 }],
        },
      })
    }
    get().setLoraBrowserOpen(false)
    get().setSidebarOpen(true)
  },

  startCivitAIDownload: async (params) => {
    try {
      await api.startCivitAIDownload(params as Parameters<typeof api.startCivitAIDownload>[0])
      get().pollCivitAIDownloads()
    } catch (e) {
      console.error('Download failed:', e)
      throw e
    }
  },

  pollCivitAIDownloads: () => {
    // Mark every invocation, including calls made while the singleton loop is
    // awaiting an older request. The active loop consumes this before exit
    // and takes a new snapshot that was initiated after the caller arrived.
    _civitDownloadPollRequested = true
    if (_civitDownloadPollTask) return

    const controller = new AbortController()
    _civitDownloadPollController = controller
    const poll = async () => {
      let consecutiveErrors = 0
      try {
        while (!controller.signal.aborted) {
          _civitDownloadPollRequested = false
          try {
            const { downloads } = await api.fetchCivitAIDownloads()
            consecutiveErrors = 0
            set({ civitDownloads: downloads })

            // Checkpoint downloads are registered on the server before their
            // terminal record is published. Refresh here, in the singleton
            // poller, so navigating away from ModelDetail cannot skip it and
            // a Content-Disposition filename change cannot break matching.
            const completedCheckpoints = downloads.filter(download =>
              download.status === 'completed'
              && !!download.model_type
              && !_civitRefreshedCheckpointDownloads.has(download.id)
            )
            if (completedCheckpoints.length > 0) {
              try {
                const knownModels = new Set(get().models.map(model => model.model_type))
                await api.reloadModels()
                await get().loadModels({ catalogOnly: true })
                const availableModels = new Set(get().models.map(model => model.model_type))
                const imported = completedCheckpoints
                  .flatMap(download => download.model_types || [download.model_type!])
                  .filter(modelType => !knownModels.has(modelType) && availableModels.has(modelType))
                set(state => {
                  if (imported.length === 0) return state
                  const enabledModels = new Set(state.enabledModels)
                  imported.forEach(modelType => enabledModels.add(modelType))
                  // A scoped default/reset can contain a disabled entry for an
                  // ID absent from the current catalog. It must not mask the
                  // newly imported companions' global enablement. Existing
                  // catalog entries are excluded above, preserving opt-outs.
                  const importedIds = new Set(imported)
                  const modelVisibilityOverrides = Object.fromEntries(
                    Object.entries(state.modelVisibilityOverrides).map(([scope, choices]) => [scope,
                      Object.fromEntries(Object.entries(choices).filter(([id]) => !importedIds.has(id))),
                    ]),
                  ) as ModelVisibilityOverrides
                  _saveEnabledModels(enabledModels, modelVisibilityOverrides)
                  return { enabledModels, modelVisibilityOverrides }
                })
                completedCheckpoints.forEach(download => {
                  _civitRefreshedCheckpointDownloads.add(download.id)
                })
              } catch (error) {
                // Keep the IDs unmarked so a later poll retries the refresh.
                console.warn('Checkpoint model refresh failed; will retry:', error)
              }
            }

            // A caller joined while this request was in flight. Its freshness
            // guarantee requires another request, even when this response has
            // no active/recent downloads and would normally end the loop.
            if (_civitDownloadPollRequested) continue

            // Keep taking snapshots while work is active and through the
            // completed row's 30-second display window. This guarantees a
            // caller that joins late still observes the terminal record.
            if (!downloads.some(download => _downloadNeedsPolling(download, Date.now()))) return
            await _waitForDownloadPoll(CIVIT_DOWNLOAD_POLL_MS, controller.signal)
          } catch (error) {
            if (controller.signal.aborted) return
            consecutiveErrors += 1
            if (_civitDownloadPollRequested) continue
            const knownWork = get().civitDownloads.some(download =>
              _downloadNeedsPolling(download, Date.now())
            )
            // Retry transient failures while the browser is open or known
            // work is active. A background adoption probe gets three retries
            // before yielding; a later caller can safely start a fresh loop.
            if (!get().loraBrowserOpen && !knownWork && consecutiveErrors > 3) {
              console.warn('Download polling paused after repeated errors:', error)
              return
            }
            const retryMs = Math.min(10_000, 1000 * (2 ** Math.min(consecutiveErrors - 1, 3)))
            await _waitForDownloadPoll(retryMs, controller.signal)
          }
        }
      } finally {
        if (_civitDownloadPollController === controller) {
          _civitDownloadPollController = null
          _civitDownloadPollTask = null
        }
      }
    }

    _civitDownloadPollTask = poll()
  },

  // Models & families
  families: [],
  models: [],
  modelsLoaded: false,
  modelsLoading: false,
  modelsLoadError: null,
  enabledModels: _loadEnabledModels() ?? new Set(DEFAULT_ENABLED_MODELS),
  modelVisibilityOverrides: _modelVisibilityOverrides,
  toggleModelEnabled: (modelType, scope) => {
    if (scope) {
      const state = get()
      state.setModelsEnabled([modelType], !isModelEnabledInScope(modelType, state.enabledModels, state.modelVisibilityOverrides, scope), scope)
      return
    }
    _markMatureModelsInitialized(get().models, [modelType])
    set(s => {
      const next = new Set(s.enabledModels)
      if (next.has(modelType)) next.delete(modelType)
      else next.add(modelType)
      _saveEnabledModels(next)
      return { enabledModels: next }
    })
  },
  resetEnabledModels: (scope) => {
    const state = get()
    const ids = state.models.map(model => model.model_type)
    if (scope) {
      const modelIds = getModelGroupsForVisibilityScope(scope, state.families, state.models)
        .flatMap(group => group.models.map(model => model.model_type))
      _markMatureModelsInitialized(state.models, modelIds)
      const overrides = { ...state.modelVisibilityOverrides,
        [scope]: defaultVisibilityForScope(scope, ids, DEFAULT_ENABLED_MODELS) }
      _saveEnabledModels(state.enabledModels, overrides)
      set({ modelVisibilityOverrides: overrides })
    } else {
      _markMatureModelsInitialized(state.models)
      const next = new Set(DEFAULT_ENABLED_MODELS)
      const overrides = defaultVisibilityOverrides(ids, DEFAULT_ENABLED_MODELS)
      _saveEnabledModels(next, overrides)
      set({ enabledModels: next, modelVisibilityOverrides: overrides })
    }
    if (!scope || scope === getModelVisibilityScope(get())) reconcileModelVisibilitySelection(get())
  },
  setAllModelsEnabled: (enabled) => {
    _markMatureModelsInitialized(get().models)
    if (enabled) {
      const all = new Set(get().models.map(m => m.model_type))
      _saveEnabledModels(all, {})
      set({ enabledModels: all, modelVisibilityOverrides: {} })
    } else {
      const empty = new Set<string>()
      _saveEnabledModels(empty, {})
      set({ enabledModels: empty, modelVisibilityOverrides: {} })
    }
  },
  setModelsEnabled: (modelTypes, enabled, scope) => {
    _markMatureModelsInitialized(get().models, modelTypes)
    if (scope) {
      set(state => {
        const overrides = { ...state.modelVisibilityOverrides,
          [scope]: { ...state.modelVisibilityOverrides[scope], ...Object.fromEntries(modelTypes.map(id => [id, enabled])) } }
        _saveEnabledModels(state.enabledModels, overrides)
        return { modelVisibilityOverrides: overrides }
      })
      const state = get()
      if (scope === getModelVisibilityScope(state)) reconcileModelVisibilitySelection(state)
      return
    }
    set(s => {
      const next = new Set(s.enabledModels)
      for (const mt of modelTypes) {
        if (enabled) next.add(mt)
        else next.delete(mt)
      }
      _saveEnabledModels(next)
      return { enabledModels: next }
    })
  },
  // Open Settings → Performance and ask the Enabled Models section to
  // expand + scroll to the given mode (fired by the ModelSelector hint).
  modelVisibilityFocus: null,
  openModelVisibility: (mode) => set({
    settingsOpen: true,
    settingsTab: 'performance',
    modelVisibilityFocus: mode,
  }),
  clearModelVisibilityFocus: () => set({ modelVisibilityFocus: null }),
  loadModels: (options) => _coalesceModelLoad(async () => {
    if (!options?.catalogOnly) set({ modelsLoading: true, modelsLoadError: null })
    try {
      // Retry only failed active controls. Re-hydrating saved navigation here
      // would discard the user's prompt/model choices after a brief outage.
      if (options?.recoverOnly && get().modelsLoaded
        && _studioPreferencesHydrated && _modelVisibilityHydrated && _h3WindowOverridesHydrated) {
        if (_modelCatalogReadFailed) {
          const data = await _readModelCatalog()
          set({families: data.families, models: _catalogModels(data.models)})
        }
        const active = get().params.model_type
        if (active && !sfxModelTypes.has(active)) {
          const [, defaultsLoaded] = await Promise.all([
            get().modelOptions?.model_type === active ? Promise.resolve() : _loadStartupOptions(get, active, true),
            _startupDefaultsPending?.modelType === active
              ? _applyModelDefaults(get, set, active, _startupDefaultsPending.baseline) : Promise.resolve(true),
          ])
          if (get().params.model_type === active && (!defaultsLoaded || get().modelOptions?.model_type !== active)) {
            throw new Error('Model settings are not available yet. Retry when Maestro is ready.')
          }
        }
        return
      }
      const shouldHydrateVisibility = !_modelVisibilityHydrated
      const shouldHydrateH3WindowOverrides = !_h3WindowOverridesHydrated
      const shouldHydrateStudioPreferences = !_studioPreferencesHydrated
      let preferencesReadFailed = false
      const [data, visibility, h3WindowPreferences, studioPreferences] = await Promise.all([
        _readModelCatalog(),
        shouldHydrateVisibility
          ? api.fetchModelVisibility()
          : Promise.resolve(null),
        shouldHydrateH3WindowOverrides
          ? api.fetchH3WindowOverrides()
          : Promise.resolve(null),
        shouldHydrateStudioPreferences
          ? api.fetchStudioPreferences().catch(error => {
              // Keep a same-origin browser cache usable during an outage,
              // but never mirror those fallback values over server settings.
              if (!_loadSettings()) throw error
              preferencesReadFailed = true
              return null
            })
          : Promise.resolve(null),
      ])
      const families = data.families
      // Keep the complete backend capability record. Director publishes a
      // stricter per-workflow contract than Studio; rebuilding model objects
      // field-by-field used to discard that metadata and leave both Director
      // selectors empty even though compatible models were enabled.
      // Inject virtual SFX (MMAudio) models alongside backend models
      const models = _catalogModels(data.models)

      // Installing a checkpoint refreshes the catalog while a user may be
      // composing or generating. Boot-time preference/default hydration
      // would overwrite those current inputs and re-enable old selections.
      if (options?.catalogOnly && get().modelsLoaded) {
        set({ families, models })
        return
      }

      if (shouldHydrateH3WindowOverrides && h3WindowPreferences) {
        _h3WindowOverridesHydrated = true
        set({ h3WindowOverrides: h3WindowPreferences.overrides || {} })
      }
      if (shouldHydrateStudioPreferences && studioPreferences) {
        _studioPreferencesHydrated = true
      }

      // Pinokio can assign a different web-server port on every launch.
      // Browser localStorage is origin-bound, so hydrate durable visibility
      // once from the server config and keep localStorage only as a
      // migration/cache layer.
      if (shouldHydrateVisibility && visibility) {
        let restoredModels: Set<string>
        let restoredOverrides: ModelVisibilityOverrides
        if (visibility.configured) {
          restoredOverrides = normalizeModelVisibilityOverrides(visibility.mode_overrides)
          restoredModels = new Set(visibility.enabled_models)
          _initializedMatureModels = new Set(
            visibility.initialized_mature_models,
          )
          _modelVisibilityDefaultsVersion = (
            visibility.defaults_version || 1
          )
        } else {
          const legacyModels = _loadEnabledModels()
          restoredModels = legacyModels ?? new Set(DEFAULT_ENABLED_MODELS)
          restoredOverrides = legacyModels ? _modelVisibilityOverrides
            : defaultVisibilityOverrides(models.map(model => model.model_type), DEFAULT_ENABLED_MODELS)
          const legacyDefaultsVersion = parseInt(
            localStorage.getItem(DEFAULTS_VERSION_KEY) || '',
            10,
          )
          _modelVisibilityDefaultsVersion = legacyModels
            ? (legacyDefaultsVersion || 1)
            : DEFAULTS_VERSION
          // An existing browser whitelist is an explicit snapshot. Mark the
          // current Mature entries initialized so migration cannot re-enable
          // one the user deliberately disabled.
          _initializedMatureModels = legacyModels
            ? new Set(
                models
                  .filter(model => model.nsfw_only)
                  .map(model => model.model_type),
              )
            : new Set()
        }
        _modelVisibilityHydrated = true
        _modelVisibilityOverrides = restoredOverrides
        set({ enabledModels: restoredModels, modelVisibilityOverrides: _modelVisibilityOverrides })
        if (!visibility.configured) _saveEnabledModels(restoredModels)
      }

      // One-time curated-defaults upgrade for existing installs (see
      // DEFAULTS_VERSION). Fresh installs already start from the full
      // DEFAULT_ENABLED_MODELS list; for them this only stamps the
      // version key.
      try {
        const storedVer = _modelVisibilityHydrated
          ? _modelVisibilityDefaultsVersion
          : (
              parseInt(
                localStorage.getItem(DEFAULTS_VERSION_KEY) || '1',
                10,
              ) || 1
            )
        if (storedVer < DEFAULTS_VERSION) {
          const additions: string[] = []
          const scopedAdditions: Partial<Record<ModelVisibilityScope, string[]>> = {}
          for (let v = storedVer + 1; v <= DEFAULTS_VERSION; v++) {
            additions.push(...(DEFAULTS_ADDED_IN[v] || []))
            for (const scope of Object.keys(SCOPED_DEFAULTS_ADDED_IN[v] || {}) as ModelVisibilityScope[]) {
              scopedAdditions[scope] = [
                ...new Set([
                  ...(scopedAdditions[scope] || []),
                  ...(SCOPED_DEFAULTS_ADDED_IN[v]?.[scope] || []),
                ]),
              ]
            }
          }
          const present = additions.filter(id => models.some(m => m.model_type === id))
          const state = get()
          const nextEnabledModels = new Set(state.enabledModels)
          present.forEach(id => nextEnabledModels.add(id))

          let nextOverrides = state.modelVisibilityOverrides
          let scopedDefaultsChanged = false
          // An empty global whitelist with no scoped choices is the saved
          // representation of All None. Keep it for these new scoped defaults.
          const preserveAllNone = state.enabledModels.size === 0
            && Object.keys(state.modelVisibilityOverrides).length === 0
          if (!preserveAllNone) {
            for (const [scope, ids] of Object.entries(scopedAdditions) as [ModelVisibilityScope, string[]][]) {
              const choices = { ...nextOverrides[scope] }
              let scopeChanged = false
              for (const id of ids) {
                // Only fill missing entries. Existing false values may be
                // deliberate opt-outs, so leave them unchanged on upgrade.
                if (!Object.prototype.hasOwnProperty.call(choices, id)) {
                  choices[id] = true
                  scopeChanged = true
                }
              }
              if (scopeChanged) {
                nextOverrides = { ...nextOverrides, [scope]: choices }
                scopedDefaultsChanged = true
              }
            }
          }
          const modelsChanged = present.some(id => !state.enabledModels.has(id))
          if (modelsChanged || scopedDefaultsChanged) {
            set({ enabledModels: nextEnabledModels, modelVisibilityOverrides: nextOverrides })
          }
          _modelVisibilityDefaultsVersion = DEFAULTS_VERSION
          localStorage.setItem(DEFAULTS_VERSION_KEY, String(DEFAULTS_VERSION))
          _saveEnabledModels(nextEnabledModels, nextOverrides)
        }
      } catch { /* localStorage blocked — defaults only apply this session */ }

      // Hydrate persisted per-mode settings from localStorage.
      //
      // Deliberately PARTIAL: only navigation, per-mode model selections,
      // step counts and H3 Sol/First Block preferences survive a page refresh. The working
      // state — prompt text and other Advanced settings (seed, LoRA
      // selection, …) — starts fresh from the model's defaults on every
      // load. The per-mode snapshots (savedParamsPerMode /
      // savedLoraPerMode / savedPromptPerMode) still carry edits across
      // MODE SWITCHES within a session, in-memory only. v1.2.0 restored
      // them here on refresh; stale text/seeds/LoRAs re-appearing after
      // a reload felt wrong, so a refresh is a clean slate again.
      const saved = _loadSettings()
      const durableConfigured = studioPreferences?.configured === true
      if (shouldHydrateStudioPreferences && !_enhancementDefaultChanged) {
        set({enhanceOnGenerationDefault: (
          studioPreferences?.enhance_on_generation_default ?? saved?.enhanceOnGenerationDefault
        ) === true})
      }
      if (shouldHydrateStudioPreferences && !_directorMusicClipChanged) {
        set({directorMusicClipSeconds: studioPreferences?.director_music_clip_seconds ?? null})
      }
      if (shouldHydrateStudioPreferences && !_directorGpuLimitsChanged) {
        set({directorVideoMaxShotFramesByModel: studioPreferences?.director_max_shot_frames_per_model ?? {}})
      }
      if (shouldHydrateStudioPreferences && studioPreferences) nativeLoraStacks = studioPreferences.krea_identity_loras ?? {}
      const restoredInferenceSteps = _normalizeRememberedSteps(
        studioPreferences?.inference_steps_per_model ?? saved?.inferenceStepsPerModel,
      )
      set({ inferenceStepsPerModel: restoredInferenceSteps })
      if (shouldHydrateStudioPreferences) {
        const savedIdentity = _normalizeRememberedKreaSettings(
          studioPreferences?.krea_identity_settings_per_model ?? saved?.kreaIdentitySettingsPerModel,
        )
        set({ kreaIdentitySettingsPerModel: _kreaIdentitySettingsChanged
          ? { ...savedIdentity, ...get().kreaIdentitySettingsPerModel } : savedIdentity })
      }
      const selectedModelPerMode: Partial<Record<GenerationMode, string>> = {
        ...(saved?.selectedModelPerMode || {}),
        ...(durableConfigured
          ? studioPreferences.selected_model_per_mode as Partial<Record<GenerationMode, string>>
          : {}),
      }
      const selectedModelPerAudioSubMode: Partial<Record<import('../types').AudioSubMode, string>> = {
        ...(saved?.selectedModelPerAudioSubMode || {}),
        ...(durableConfigured
          ? studioPreferences.selected_model_per_audio_sub_mode as Partial<Record<import('../types').AudioSubMode, string>>
          : {}),
      }
      const rememberedAudioModel = selectedModelPerMode.audio || ''
      const requestedAudioSubMode = durableConfigured
        ? studioPreferences.audio_sub_mode
        : saved?.audioSubMode
      const restoredAudioSubMode: import('../types').AudioSubMode = (
        requestedAudioSubMode === 'speech'
        || requestedAudioSubMode === 'music'
        || requestedAudioSubMode === 'sfx'
        || requestedAudioSubMode === 'mixer'
        || requestedAudioSubMode === 'revoice'
      ) ? requestedAudioSubMode : _audioSubModeForModel(rememberedAudioModel)
      const requestedVideoWorkflow = durableConfigured
        ? studioPreferences.studio_video_workflow
        : saved?.studioVideoWorkflow
      const requestedImageWorkflow = durableConfigured
        ? studioPreferences.studio_image_workflow
        : saved?.studioImageWorkflow
      const restoredImageWorkflow = _normalizeStudioImageWorkflow(requestedImageWorkflow)
        ?? get().studioImageWorkflow
      const h3Preferences = durableConfigured
        ? studioPreferences.h3_optimizations
        : saved?.h3OptimizationPreferences
      const restoredH3Attention: '' | 'sol' | 'sla' | 'veda' | 'sdpa' | 'sage2' = (
        h3Preferences?.override_attention === 'sol'
        || h3Preferences?.override_attention === 'sla'
        || h3Preferences?.override_attention === 'veda'
        || h3Preferences?.override_attention === 'sdpa'
        || h3Preferences?.override_attention === 'sage2'
      ) ? h3Preferences.override_attention : ''
      const restoredH3OptimizationPreferences = {
        override_attention: restoredH3Attention,
        skip_steps_cache_type: h3Preferences?.skip_steps_cache_type === 'first_block'
          ? 'first_block' as const
          : '' as const,
        ...(typeof h3Preferences?.skip_steps_multiplier === 'number'
          ? { skip_steps_multiplier: h3Preferences.skip_steps_multiplier }
          : {}),
        ...(typeof h3Preferences?.skip_steps_start_step_perc === 'number'
          ? { skip_steps_start_step_perc: h3Preferences.skip_steps_start_step_perc }
          : {}),
      }
      if (shouldHydrateStudioPreferences) {
        let cachedMusicVersion = 0
        try { cachedMusicVersion = Number(localStorage.getItem(MUSIC_DEFAULTS_KEY)) || 0 } catch { /* optional cache */ }
        _musicDefaultsVersion = studioPreferences?.music_defaults_version ?? cachedMusicVersion
        const migrateMusicDefault = _musicDefaultsVersion < MUSIC_DEFAULTS_VERSION
          && models.some(model => model.model_type === DEFAULT_MUSIC_MODEL)
        if (migrateMusicDefault) {
          selectedModelPerAudioSubMode.music = DEFAULT_MUSIC_MODEL
          if (restoredAudioSubMode === 'music' || isMusicModelType(rememberedAudioModel)) {
            selectedModelPerMode.audio = DEFAULT_MUSIC_MODEL
          }
          const enabled = new Set(get().enabledModels).add(DEFAULT_MUSIC_MODEL)
          set({ enabledModels: enabled, directorMusicModel: DEFAULT_MUSIC_MODEL })
          _saveEnabledModels(enabled)
          _musicDefaultsVersion = MUSIC_DEFAULTS_VERSION
        } else if (studioPreferences?.director_music_model) {
          set({directorMusicModel: studioPreferences.director_music_model})
        }
        try { localStorage.setItem(MUSIC_DEFAULTS_KEY, String(_musicDefaultsVersion)) } catch { /* durable copy remains */ }
      }
      let mode = get().generationMode
      let initialModelType: string

      if (saved || durableConfigured) {
        // Restore saved generation mode
        mode = (
          durableConfigured
            ? studioPreferences.generation_mode
            : saved?.generationMode
        ) || mode
        // Validate saved model for this mode still exists
        const savedModel = mode === 'audio'
          ? selectedModelPerAudioSubMode[restoredAudioSubMode] || selectedModelPerMode.audio
          : selectedModelPerMode[mode]
        const bootEnabled = enabledModelsForContext(get(), getModelVisibilityScope({ ...get(), generationMode: mode,
          studioVideoWorkflow: _normalizeStudioVideoWorkflow(requestedVideoWorkflow, models.find(model => model.model_type === savedModel)) ?? get().studioVideoWorkflow,
          studioImageWorkflow: restoredImageWorkflow, audioSubMode: restoredAudioSubMode,
        }))
        initialModelType = savedModel
          && bootEnabled.has(kreaSource(savedModel))
          && models.some(m => m.model_type === savedModel)
          ? savedModel
          : getDefaultModelForMode(mode, families, models, bootEnabled)
        const bootedIntoRecast = mode === 'avatar'
          && (initialModelType === 'scail2_14B_recast_fast' || initialModelType === 'scail2_14B')
        const bootedIntoRepaint = mode === 'avatar'
          && initialModelType === 'scail2_14B_fast'
        const initialModel = models.find(model => model.model_type === initialModelType)
        const restoredVideoWorkflow = _normalizeStudioVideoWorkflow(
          requestedVideoWorkflow,
          initialModel,
        ) ?? (_isOmniVideoModel(initialModel) ? 'references' : get().studioVideoWorkflow)

        set(s => ({
          families,
          models,
          modelsLoaded: !preferencesReadFailed,
          generationMode: mode,
          ...(bootedIntoRecast
            ? { editSubMode: 'recast' as const }
            : bootedIntoRepaint
              ? { editSubMode: 'restyle' as const }
              : {}),
          // Seed the VALIDATED boot model into the map (the saved entry
          // may point at a removed model) — _applyModelDefaults' race
          // guard compares against selectedModelPerMode[mode].
          selectedModelPerMode: { ...selectedModelPerMode, [mode]: initialModelType },
          selectedModelPerAudioSubMode,
          studioVideoWorkflow: restoredVideoWorkflow,
          studioImageWorkflow: restoredImageWorkflow,
          audioSubMode: restoredAudioSubMode,
          h3OptimizationPreferences: restoredH3OptimizationPreferences,
          // Mode-shaping mirrored from setGenerationMode: booting into
          // image mode needs image_mode 1 + Auto resolution. These used
          // to arrive via the restored params snapshot.
          ...(mode === 'image' ? { resolutionPreset: 'auto' as ResolutionPreset, aspectRatio: 'auto' as AspectRatio } : {}),
          params: {
            ...s.params,
            model_type: initialModelType || s.params.model_type,
            ...(mode === 'image' ? {
              image_mode: restoredImageWorkflow === 'inpaint' || restoredImageWorkflow === 'outpaint' ? 2 : 1,
              _studio_image_workflow: restoredImageWorkflow,
            } : {}),
            ...(mode === 'video' ? {
              image_mode: restoredVideoWorkflow === 'extend' ? 3 : restoredVideoWorkflow === 'blend' ? 4 : 0,
              _studio_video_workflow: restoredVideoWorkflow,
            } : {}),
            ...clearPikaFlexCacheSettings(
              initialModelType,
              { ...restoredH3OptimizationPreferences },
            ),
          },
        }))
      } else {
        initialModelType = getDefaultModelForMode(
          mode,
          families,
          models,
          get().enabledModels,
        )
        set(s => ({
          families,
          models,
          modelsLoaded: !preferencesReadFailed,
          selectedModelPerMode: { ...selectedModelPerMode, [mode]: initialModelType },
          selectedModelPerAudioSubMode,
          ...(mode === 'image' ? { resolutionPreset: 'auto' as ResolutionPreset, aspectRatio: 'auto' as AspectRatio } : {}),
          params: {
            ...s.params,
            model_type: initialModelType || s.params.model_type,
            ...(mode === 'image' ? { image_mode: 1 } : {}),
          },
        }))
      }

      // A remembered model must still be visible in the restored workflow.
      // Scoped additions may be absent from the legacy global whitelist.
      const bootState = get()
      const bootScope = getModelVisibilityScope(bootState)
      const bootChoices = getModelGroupsForVisibilityScope(bootScope, families, models).flatMap(group => group.models)
        .filter(model => isModelEnabledInScope(model.model_type, bootState.enabledModels, bootState.modelVisibilityOverrides, bootScope)
          && (!model.nsfw_only || bootState.servicesConfig?.nsfw_mode))
      if (!bootChoices.some(model => model.model_type === kreaSource(initialModelType)) && bootChoices[0]) {
        initialModelType = bootChoices[0].model_type
        set(state => ({ params: { ...state.params, model_type: initialModelType },
          selectedModelPerMode: { ...state.selectedModelPerMode, [mode]: initialModelType } }))
      }

      // Load LoRAs, model options, and tuned defaults for the initial
      // model. The defaults hydration (steps, guidance, LM sampling…)
      // must run on every boot now that saved params don't rehydrate —
      // without it the sliders would show INITIAL_PARAMS' generic values
      // instead of the model's.
      const mt = initialModelType || get().params.model_type
      if (nativeLoraStacks[mt]) {
        const stack = nativeLoraStacks[mt]
        set(s => ({ params: { ...s.params, ...restoredLoras(stack) }, loraWeights: stack }))
      }
      let modelSettingsUnavailable = false
      if (mt && !sfxModelTypes.has(mt)) {
        const [, defaultsLoaded] = await Promise.all([
          _loadStartupOptions(get, mt), _applyModelDefaults(get, set, mt),
        ])
        modelSettingsUnavailable = get().params.model_type === mt
          && (!defaultsLoaded || get().modelOptions?.model_type !== mt)
        get().loadLoras(mt)
      }
      if (preferencesReadFailed) {
        throw new Error('Using cached preferences while Maestro reconnects. Retry to restore saved settings.')
      }
      if (
        mode === 'video'
        && ['frames', 'references', 'avatar'].includes(get().studioVideoWorkflow)
      ) {
        get().setStudioVideoCreateRoute(get().studioVideoCreateRoute)
      }
      // Migrate browser-only preferences to the durable server record and
      // refresh its validated model selections after defaults/fallbacks.
      _persistStickyStudioPreferences(get())
      // Refresh the lora_id ↔ filename map from /installed and reconcile
      // any filename renames since save (LoRA version updates land here
      // transparently — saved weights/activations carry over to the new
      // filename without user intervention).
      get().refreshLoraIdMap()

      // Auto-enable each Mature model once, then preserve an explicit
      // disable. The initialized IDs live in the same server-side visibility
      // record, so a changing Pinokio port cannot reset this decision.
      const cfg = get().servicesConfig
      if (cfg?.nsfw_mode && _modelVisibilityHydrated) {
        set(s => {
          const next = _enableUninitializedMatureModels(
            models,
            s.enabledModels,
          )
          if (!next) return s
          _saveEnabledModels(next)
          return { enabledModels: next }
        })
      }
      // Finish the one-time preference/LoRA migration even when just the
      // active model's metadata failed. Recovery then only retries those
      // controls and never rehydrates over an in-progress prompt.
      const finalModel = get().params.model_type
      if (finalModel && finalModel !== mt && !sfxModelTypes.has(finalModel)) {
        const [, defaultsLoaded] = await Promise.all([
          _loadStartupOptions(get, finalModel), _applyModelDefaults(get, set, finalModel),
        ])
        modelSettingsUnavailable = get().params.model_type === finalModel
          && (!defaultsLoaded || get().modelOptions?.model_type !== finalModel)
      }
      if (modelSettingsUnavailable) {
        throw new Error('Model settings are not available yet. Retry when Maestro is ready.')
      }
    } catch (e) {
      console.error('Failed to load models:', e)
      if (options?.catalogOnly) throw e
      set({ modelsLoadError: e instanceof Error ? e.message : 'Could not load model controls.' })
    } finally {
      if (!options?.catalogOnly) set({ modelsLoading: false })
    }
  }, options?.catalogOnly),

  resolutionPreset: '720p',
  setResolutionPreset: (preset) => {
    const state = get()
    // Auto is source-aspect-driven; keep the displayed ratio truthful.
    const ratio = preset === 'auto' && state.modelOptions?.supports_auto_aspect
      ? 'auto' : state.aspectRatio
    const resolution = resolveResolution(state.modelOptions, preset, ratio)
    set(s => ({
      resolutionPreset: preset,
      aspectRatio: ratio,
      params: { ...s.params, resolution },
      ...(resolution !== s.params.resolution ? {
        // A locked Pika window is an explicit native-pass choice. Keep it
        // pinned to the newly selected canvas so Auto does not replace it.
        restoredWindowSelectionKey: s.slidingWindowLocked
          && isPikaFlexModelType(s.params.model_type, s.modelOptions)
          ? h3WindowOverrideKey(s.params.model_type, resolution)
          : null,
      } : {}),
      h3WindowPlan: null,
    }))
  },

  aspectRatio: '16:9',
  setAspectRatio: (ratio) => {
    const state = get()
    // Auto resolution follows the source aspect. Choosing an explicit ratio
    // needs concrete dimensions for images and source-aware video models.
    const preset = (state.generationMode === 'image'
      || (state.generationMode === 'video' && state.modelOptions?.supports_auto_aspect === true))
      && state.resolutionPreset === 'auto' && ratio !== 'auto'
      ? '720p' : state.resolutionPreset
    const resolution = resolveResolution(state.modelOptions, preset, ratio)
    set(s => ({
      resolutionPreset: preset,
      aspectRatio: ratio,
      params: { ...s.params, resolution },
      ...(resolution !== s.params.resolution ? {
        // Aspect changes use the same model/resolution key transition.
        restoredWindowSelectionKey: s.slidingWindowLocked
          && isPikaFlexModelType(s.params.model_type, s.modelOptions)
          ? h3WindowOverrideKey(s.params.model_type, resolution)
          : null,
      } : {}),
      h3WindowPlan: null,
    }))
  },

  durationSeconds: 5,
  setDurationSeconds: (requested) => {
    const state = get()
    const options = state.modelOptions
    if (options?.audio_only && options.speech_auto_duration && options.duration_slider) {
      if (!Number.isFinite(requested)) return
      const ds = options.duration_slider
      const seconds = requested === 0 && options.speech_auto_duration
        ? 0 : Math.max(1, Math.min(ds.max, requested))
      if (state.durationSeconds === seconds && state.params.duration_seconds === seconds) return
      set({ durationSeconds: seconds, params: { ...state.params, duration_seconds: seconds } })
      return
    }
    if (state.params.model_type === 'viggle_animate' && Number.isFinite(requested)) {
      const range = viggleTimeline(state.params, state.activeWorkspace)
      const frames = Math.max(1, Math.floor(Math.min(requested, range.length || 3600, 3600) * 24 + 1e-6))
      if (state.params.video_length === frames && state.durationSeconds === frames / 24
        && state.params.sliding_window_size === 124 && state.slidingWindowSeconds === 124 / 24) return
      set({durationSeconds: frames / 24, slidingWindowSeconds: 124 / 24,
        params: {...state.params, video_length: frames, sliding_window_size: 124}})
      return
    }
    // Legacy Fish backends expose a manual audio slider without Auto/segment flags.
    if (options?.audio_only && options.duration_slider
      && (options.audio_segment_max_seconds || isFishSpeechArchitecture(options.architecture))) {
      const ds = options.duration_slider
      const seconds = Math.max(ds.min, Math.min(ds.max,
        Number.isFinite(requested) ? requested : ds.default ?? ds.min))
      if (state.durationSeconds === seconds && state.params.duration_seconds === seconds) return
      set({ durationSeconds: seconds, params: { ...state.params, duration_seconds: seconds,
        minimax_h3_multi_window: false, minimax_h3_reference_sequence: false } })
      return
    }
    if (options && isPikaFlexSinglePass(options)) {
      if (!Number.isFinite(requested)) return
      const fps = options.fps || 24
      const minimumFrames = options.frames_minimum || 124
      const maximumFrames = h3MaximumFrames(options, false) ?? options.frames_maximum ?? 362
      const step = Math.max(1, options.frames_steps || 17)
      const frames = normalizeH3ClipFrames(
        Math.round(requested * fps),
        minimumFrames,
        maximumFrames,
        step,
      )
      const seconds = frames / fps
      if (state.params.video_length === frames
        && state.params.sliding_window_size === frames
        && state.durationSeconds === seconds
        && state.slidingWindowSeconds === seconds
        && state.params.sliding_window_memory_override === false
        && state.params.minimax_h3_extended_duration === false
        && state.params.minimax_h3_multi_window === false
        && state.params.minimax_h3_reference_sequence === false
        && !hasPikaFlexStaleSequenceFields(state.params)) return
      const nextParams = {
        ...state.params,
        video_length: frames,
        sliding_window_size: frames,
        sliding_window_overlap: 0,
        sliding_window_discard_last_frames: 0,
        sliding_window_memory_override: false,
        minimax_h3_extended_duration: false,
        minimax_h3_multi_window: false,
        minimax_h3_reference_sequence: false,
      }
      clearPikaFlexSequenceFields(nextParams)
      delete nextParams.ltx_window_prompts
      set({
        durationSeconds: seconds,
        slidingWindowSeconds: seconds,
        slidingWindowLocked: false,
        params: nextParams,
        h3WindowPlan: null,
        promptEnhanceError: null,
      })
      return
    }
    if (!Number.isFinite(requested)) return
    const fps = options?.fps || 16
    const isH3 = String(options?.architecture || '').startsWith('minimax_h3')
    const isLtx = options?.multi_window_sequence_controls === true
    const sw = options?.sliding_window_defaults
    const minimumFrames = options?.frames_minimum || fps
    const maximumFrames = h3MaximumFrames(options, state.params.minimax_h3_extended_duration) || Math.round(3600 * fps)
    const step = Math.max(1, options?.frames_steps || 1)
    const context = state.studioVideoWorkflow === 'extend' && options?.sliding_window
      ? Math.max(0, state.slidingWindowOverlap - 1) : 0
    const minimum = Math.max(1, (minimumFrames - context) / fps)
    const canSequence = isH3 || isLtx || options?.sliding_window
    const maximum = canSequence ? 3600 : maximumFrames / fps
    let seconds = Math.max(minimum, Math.min(maximum, requested))
    let frames = Math.round(seconds * fps)
    const policy = options?.omni_reference ? options.omni_sequence_memory_policy : options?.sliding_window_memory_policy
    // Ref2VA uses one stable capacity, regardless of whether this particular
    // timeline needs one or several passes. A sequence-dependent recommendation
    // used to toggle itself forever when Extend consumed source-tail context.
    const recommendation = options?.omni_reference
      ? recommendedH3OmniSequenceProfile(policy, state.params.resolution,
          state.systemStats?.gpu.vram_total_gb ?? 0, minimumFrames, maximumFrames, step,
          state.systemStats?.ram?.total_gb ?? 0)
      : recommendedH3PassProfile(policy, state.params.resolution, state.systemStats?.gpu.vram_total_gb ?? 0, state.systemStats?.ram?.total_gb ?? 0)
    const windowMin = sw?.window_min ?? minimumFrames
    const windowMax = state.params.minimax_h3_extended_duration && supportsH3ExtendedDuration(options)
      ? maximumFrames : sw?.window_max ?? maximumFrames
    const capFrames = Math.max(windowMin, Math.min(windowMax,
      state.slidingWindowLocked ? Math.round(state.slidingWindowSeconds * fps)
        : recommendation?.frames ?? (recommendation?.supported === false ? windowMin : windowMax)))
    if (isH3 && frames + context <= capFrames + 1) {
      frames = Math.max(Math.round(minimum * fps), normalizeH3NativeFrames(
        frames + context, minimumFrames, maximumFrames, step) - context)
      seconds = frames / fps
    }
    // Container metadata often differs by a millisecond from its frame count.
    // Keep UI planning on the same integer timeline used by the backend.
    seconds = frames / fps
    let windowFrames = Math.round(state.slidingWindowSeconds * fps)
    if (canSequence && !state.slidingWindowLocked) {
      const windowStep = Math.max(1, sw?.window_step ?? step)
      const needed = windowMin + Math.ceil((frames + context - windowMin) / windowStep) * windowStep
      windowFrames = state.params._duration_planning_mode === 'windows'
        ? capFrames : Math.max(windowMin, Math.min(capFrames, needed))
    }
    const wantsSequence = (isH3 || isLtx) && frames > windowFrames - context
    const sequenceKey = isLtx ? 'ltx_multi_window'
      : options?.omni_reference ? 'minimax_h3_reference_sequence' : 'minimax_h3_multi_window'
    // A rounded request is often identical to the stored native duration.
    // Returning the original state is essential: React effects must not turn
    // an unrepresentable duration into repeated Zustand notifications.
    if (Math.abs(state.durationSeconds - seconds) < 1e-8
      && state.params.video_length === frames
      && Math.abs(state.slidingWindowSeconds * fps - windowFrames) < 1e-8
      && state.params.sliding_window_size === windowFrames
      && (!(isH3 || isLtx) || state.params[sequenceKey] === wantsSequence)
      && !(options?.minimax_h3_pika_flex && (options.omni_reference
        ? state.params.minimax_h3_multi_window === true : state.params.minimax_h3_reference_sequence === true))
      && !(options?.minimax_h3_pika_flex && options.omni_reference
        && state.params.minimax_h3_sequence_continuity === false)) return
    const nextParams = { ...state.params, video_length: frames, sliding_window_size: windowFrames,
      ...((isH3 || isLtx) ? { [sequenceKey]: wantsSequence } : {}),
      ...(options?.omni_reference ? { minimax_h3_sequence_clip_frames: windowFrames } : {}),
      ...(options?.minimax_h3_pika_flex ? { minimax_h3_extended_duration: false,
        minimax_h3_multi_window: !options.omni_reference && wantsSequence,
        minimax_h3_reference_sequence: !!options.omni_reference && wantsSequence,
        ...(options.omni_reference ? { minimax_h3_sequence_continuity: true } : {}) } : {}) }
    delete nextParams.ltx_window_prompts
    set({ durationSeconds: seconds, slidingWindowSeconds: windowFrames / fps,
      params: nextParams,
      h3WindowPlan: null,
      promptEnhanceError: null })
    get().syncClipCount()
  },

  guideVideoFps: null,
  setGuideVideoFps: (fps) => set({ guideVideoFps: fps }),

  slidingWindowSeconds: 5,
  setSlidingWindowSeconds: (s) => {
    const state = get()
    const options = state.modelOptions
    const fps = options?.fps ?? 16
    const swDefaults = options?.sliding_window_defaults
    const isH3 = String(options?.architecture || '').startsWith('minimax_h3')
    const isLtxSequence = options?.multi_window_sequence_controls === true
    const h3Maximum = h3MaximumFrames(
      options,
      state.params.minimax_h3_extended_duration,
    ) ?? 345
    let frames = Math.round(s * fps)
    if (isH3) {
      frames = normalizeH3NativeFrames(
        frames,
        options?.frames_minimum ?? 124,
        h3Maximum,
        options?.frames_steps ?? 17,
      )
    } else if (swDefaults) {
      const minimum = swDefaults.window_min ?? 1
      const maximum = swDefaults.window_max ?? frames
      const step = Math.max(1, swDefaults.window_step ?? 1)
      frames = minimum + Math.round((frames - minimum) / step) * step
      frames = Math.max(minimum, Math.min(maximum, frames))
    }
    const seconds = frames / fps
    if (Math.abs(state.slidingWindowSeconds - seconds) < 1e-8
      && state.params.sliding_window_size === frames) return

    const preserveWindowCount = state.generationMode === 'video'
      && state.params._duration_planning_mode === 'windows'
      && (isH3 || isLtxSequence || options?.sliding_window === true)
    let nextDuration: number | undefined
    let nextWindowCount: number | undefined
    if (preserveWindowCount) {
      const hardCutOmni = options?.omni_reference === true
        && state.params.minimax_h3_sequence_continuity === false
      const overlapFrames = hardCutOmni
        ? 0
        : _normalizeSlidingWindowOverlap(state.slidingWindowOverlap, swDefaults)
      const discardFrames = hardCutOmni
        ? 0
        : swDefaults?.discard_last_frames ?? 0
      const normalizeWindowFrames = (value: number) => {
        if (isH3) {
          return normalizeH3NativeFrames(
            value,
            options?.frames_minimum ?? 124,
            // The experiment may have just been disabled. Count the old
            // timeline with its actual capacity before applying the new cap.
            Math.max(h3Maximum, value),
            options?.frames_steps ?? 17,
          )
        }
        return normalizeSlidingWindowFrames(value, swDefaults)
      }
      const oldWindowFrames = normalizeWindowFrames(
        Math.round(state.slidingWindowSeconds * fps),
      )
      const firstWindowFrames = (state.studioVideoWorkflow === 'extend'
        && options?.sliding_window === true
        && !hardCutOmni)
        ? continuationFirstWindowFrames(oldWindowFrames, overlapFrames)
        : oldWindowFrames
      const durationFrames = isH3
        ? h3TimelineFrames(state.durationSeconds, fps, h3Maximum)
        : Math.max(1, Math.round(state.durationSeconds * fps))
      const currentPlan = durationWindowPlan(
        durationFrames / fps,
        oldWindowFrames / fps,
        overlapFrames / fps,
        discardFrames / fps,
        firstWindowFrames / fps,
      )
      const nextFirstWindowFrames = (state.studioVideoWorkflow === 'extend'
        && options?.sliding_window === true
        && !hardCutOmni)
        ? continuationFirstWindowFrames(frames, overlapFrames)
        : frames
      const nextPlan = wholeWindowDuration(
        currentPlan.windowCount,
        seconds,
        overlapFrames / fps,
        discardFrames / fps,
        3600,
        nextFirstWindowFrames / fps,
      )
      const totalFrames = Math.max(1, Math.round(nextPlan.generatedSeconds * fps))
      nextDuration = totalFrames / fps
      nextWindowCount = nextPlan.windowCount
    }

    const nextParams = {
      ...state.params,
      sliding_window_size: frames,
      ...(nextDuration == null ? {} : {
        video_length: Math.max(1, Math.round(nextDuration * fps)),
      }),
      ...(
        options?.omni_reference === true
        && (state.params.minimax_h3_reference_sequence === true || preserveWindowCount)
          ? { minimax_h3_sequence_clip_frames: frames }
          : {}
      ),
      ...(preserveWindowCount && (isH3 || isLtxSequence)
        ? {
            [options?.omni_reference === true
              ? 'minimax_h3_reference_sequence'
              : isLtxSequence ? 'ltx_multi_window' : 'minimax_h3_multi_window']:
              (nextWindowCount ?? 1) > 1,
          }
        : {}),
    }
    delete nextParams.ltx_window_prompts
    set({
      slidingWindowSeconds: seconds,
      ...(nextDuration == null ? {} : { durationSeconds: nextDuration }),
      params: nextParams,
      h3WindowPlan: null,
      promptEnhanceError: null,
    })
    get().syncClipCount()
  },

  slidingWindowOverlap: 5,
  setSlidingWindowOverlap: (frames) => {
    set(state => {
      const normalized = _normalizeSlidingWindowOverlap(
        frames,
        state.modelOptions?.sliding_window_defaults,
      )
      const nextParams = { ...state.params, sliding_window_overlap: normalized }
      delete nextParams.ltx_window_prompts
      return {
        slidingWindowOverlap: normalized,
        params: nextParams,
        h3WindowPlan: null,
        promptEnhanceError: null,
      }
    })
  },
  slidingWindowLocked: false,
  restoredWindowSelectionKey: null,
  setH3ExtendedDuration: (enabled) => {
    const state = get()
    if (!supportsH3ExtendedDuration(state.modelOptions)) return
    const fps = state.modelOptions?.fps ?? 24
    const frames = h3MaximumFrames(state.modelOptions, enabled) ?? 345
    const preserveWindowCount = state.generationMode === 'video'
      && state.params._duration_planning_mode === 'windows'
    const manualWindow = enabled || preserveWindowCount
    set({
      slidingWindowLocked: manualWindow,
      h3WindowPlan: null,
      promptEnhanceError: null,
      params: { ...state.params,
        minimax_h3_extended_duration: enabled,
        sliding_window_memory_override: manualWindow,
        minimax_h3_sequence_memory_override: manualWindow,
        minimax_h3_sequence_clip_frames: frames,
        // Time keeps its target; Window keeps its count. Auto exits when
        // enabling an experimental manual limit.
        ...(enabled && !preserveWindowCount
          ? { _duration_planning_mode: 'duration' as const } : {}),
      },
    })
    get().setSlidingWindowSeconds(frames / fps)
    get().setDurationSeconds(get().durationSeconds)
  },
  setSlidingWindowLocked: (locked) => set(state => {
    const isH3 = String(state.modelOptions?.architecture || '').startsWith('minimax_h3')
    return {
      slidingWindowLocked: locked,
      params: isH3 ? {
          ...state.params,
          sliding_window_memory_override: locked,
          ...(state.modelOptions?.omni_reference === true
            ? { minimax_h3_sequence_memory_override: locked }
            : {}),
      } : state.params,
      h3WindowPlan: null,
      promptEnhanceError: null,
    }
  }),
  h3WindowOverrides: {},
  saveH3WindowOverride: (modelType, resolution, frames) => {
    const state = get()
    if (state.titleGenerationContext) return
    const minimum = state.modelOptions?.frames_minimum ?? 124
    const maximum = state.modelOptions?.frames_maximum ?? 345
    const step = state.modelOptions?.frames_steps ?? 17
    const normalizedFrames = normalizeH3NativeFrames(
      frames,
      minimum,
      maximum,
      step,
    )
    const key = h3WindowOverrideKey(modelType, resolution)
    const next = { ...state.h3WindowOverrides, [key]: normalizedFrames }
    set({ h3WindowOverrides: next })
    _saveH3WindowOverrides(next)
  },
  clearH3WindowOverride: (modelType, resolution) => {
    const state = get()
    if (state.titleGenerationContext) return
    const key = h3WindowOverrideKey(modelType, resolution)
    if (!(key in state.h3WindowOverrides)) return
    const next = { ...state.h3WindowOverrides }
    delete next[key]
    set({ h3WindowOverrides: next })
    _saveH3WindowOverrides(next)
  },

  outputCount: 1,
  setOutputCount: (n) => set(s => ({
    outputCount: n,
    params: { ...s.params, repeat_generation: n },
  })),

  startImage: null,
  endImage: null,
  setStartImage: (f) => {
    set(s => ({
      startImage: f,
      params: f === null ? { ...s.params, image_start: undefined } : s.params,
      h3WindowPlan: null,
    }))
    get().reconcileStudioVideoCreateRoute(f ? 'Start frame added' : 'Start frame removed')
  },
  setEndImage: (f) => {
    set(s => ({
      endImage: f,
      params: f === null ? { ...s.params, image_end: undefined } : s.params,
      h3WindowPlan: null,
    }))
    get().reconcileStudioVideoCreateRoute(f ? 'End frame added' : 'End frame removed')
  },

  imageWorkflowSourceFile: null,
  imageWorkflowSourcePath: '',
  imageWorkflowSourceUrl: '',
  setImageWorkflowSource: (source) => set(state => ({
    imageWorkflowSourceFile: source?.file ?? null,
    imageWorkflowSourcePath: source?.path ?? '',
    imageWorkflowSourceUrl: source?.url ?? '',
    params: source
      ? state.params
      : { ...state.params, image_guide: undefined },
  })),
  imageWorkflowMaskFile: null,
  imageWorkflowMaskPath: '',
  imageWorkflowMaskUrl: '',
  setImageWorkflowMask: (source) => set(state => ({
    imageWorkflowMaskFile: source?.file ?? null,
    imageWorkflowMaskPath: source?.path ?? '',
    imageWorkflowMaskUrl: source?.url ?? '',
    params: source
      ? state.params
      : { ...state.params, image_mask: undefined },
  })),
  imageOutpaintPadding: { top: 25, bottom: 25, left: 25, right: 25 },
  setImageOutpaintPadding: (side, value) => set(state => ({
    imageOutpaintPadding: {
      ...state.imageOutpaintPadding,
      [side]: Math.max(0, Math.min(100, Math.round(value / 5) * 5)),
    },
  })),
  resetImageOutpaintPadding: () => set({
    imageOutpaintPadding: { top: 25, bottom: 25, left: 25, right: 25 },
  }),

  // Image references
  imageRefs: [],
  imageRefType: '',
  removeBackgroundRefs: false,
  addImageRef: (file) => {
    set(s => ({ imageRefs: [...s.imageRefs, file] }))
    get().reconcileStudioVideoCreateRoute('Frame reference added')
  },
  removeImageRef: (index) => {
    set(s => {
      const updated = s.imageRefs.filter((_, i) => i !== index)
      return {
        imageRefs: updated,
        params: updated.length === 0 ? { ...s.params, image_refs: undefined } : s.params,
      }
    })
    get().reconcileStudioVideoCreateRoute('Frame reference removed')
  },
  reorderImageRefs: (from, to) => set(s => {
    const refs = [...s.imageRefs]
    const [moved] = refs.splice(from, 1)
    refs.splice(to, 0, moved)
    return { imageRefs: refs }
  }),
  setImageRefType: (type) => set({ imageRefType: type }),
  setRemoveBackgroundRefs: (v) => set({ removeBackgroundRefs: v }),

  // Voice clone postprocessing state — defaults are off / empty so
  // existing generations are unaffected.
  voiceCloneEnabled: false,
  setVoiceCloneEnabled: (v) => set({ voiceCloneEnabled: v }),
  voiceCloneMode: 'single',
  setVoiceCloneMode: (v) => set({ voiceCloneMode: v }),
  voiceCloneRefs: [],
  setVoiceCloneRef: (index, ref) => set(s => {
    const next = [...s.voiceCloneRefs]
    if (ref === null) {
      next.splice(index, 1)
    } else {
      while (next.length <= index) next.push({ filename: '', path: '' })
      next[index] = ref
    }
    return { voiceCloneRefs: next }
  }),

  // ── Tools area (standalone post-processing on an existing clip) ──────
  toolsTool: 'upscale',
  toolsUpscaleMedia: 'video',
  setToolsUpscaleMedia: (media) => set(state => ({
    toolsUpscaleMedia: media,
    ...(media === 'image'
      ? { studioImageWorkflow: 'upscale' as StudioImageWorkflow }
      : { studioVideoWorkflow: 'upscale' as StudioVideoWorkflow }),
    ...(state.toolsUpscaleMedia !== media ? {
      toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null,
    } : {}),
  })),
  setToolsTool: (t) => set(state => t === 'upscale'
    ? state.toolsUpscaleMedia === 'image'
      ? { toolsTool: t, studioImageWorkflow: 'upscale' }
      : { toolsTool: t, studioVideoWorkflow: 'upscale' }
    : t === 'film_grain'
      ? {
          toolsTool: t,
          toolsUpscaleMedia: 'video',
          studioVideoWorkflow: 'film_grain',
          filmGrainIntensity: state.filmGrainIntensity > 0
            ? state.filmGrainIntensity
            : 0.15,
          ...(state.toolsUpscaleMedia === 'image' ? {
            toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null,
          } : {}),
        }
      : { toolsTool: t, audioSubMode: 'revoice' }),
  toolsSourcePath: null,
  toolsSourceName: null,
  toolsSourceUrl: null,
  setToolsSource: (src) => set(src
    ? { toolsSourcePath: src.path, toolsSourceName: src.name, toolsSourceUrl: src.url }
    : { toolsSourcePath: null, toolsSourceName: null, toolsSourceUrl: null }),
  toolsUpscaleMethod: 'flashvsr2',
  setToolsUpscaleMethod: (m) => set({ toolsUpscaleMethod: m }),
  toolsRevoiceMode: 'single',
  setToolsRevoiceMode: (m) => set({ toolsRevoiceMode: m }),
  toolsRevoiceRefs: [null, null],
  setToolsRevoiceRef: (index, ref) => set(s => {
    const next = [...s.toolsRevoiceRefs]
    while (next.length <= index) next.push(null)
    next[index] = ref
    return { toolsRevoiceRefs: next }
  }),
  runTool: async () => {
    const s = get()
    const source = s.toolsSourcePath
    if (!source) return
    const tool = s.toolsTool

    // Revoice needs at least one resolved voice reference.
    const refPaths = s.toolsRevoiceRefs
      .filter((r): r is { filename: string; path: string } => !!r && !!r.path)
      .map(r => r.path)
    if (tool === 'revoice' && refPaths.length === 0) return
    if (tool === 'film_grain' && s.filmGrainIntensity <= 0) return

    const submittingMessage = tool === 'upscale'
      ? 'Submitting upscale...'
      : tool === 'film_grain'
        ? 'Submitting film grain...'
        : 'Submitting revoice...'
    const runningMessage = tool === 'upscale'
      ? 'Upscaling...'
      : tool === 'film_grain'
        ? 'Applying film grain...'
        : 'Replacing voice...'

    // Placeholder job tile — mirrors the blend/edit submit pattern so the
    // progress shows in the main feed and the gallery refreshes on completion.
    const newJob: GenerationJob = {
      id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
      phase: '', message: submittingMessage,
      outputFiles: [], error: null, oomInfo: null,
    }
    set(st => ({ isGenerating: true, jobs: [newJob, ...st.jobs] }))

    try {
      const result = tool === 'upscale'
        ? await api.submitToolUpscale({
            media_path: source,
            media_type: s.toolsUpscaleMedia,
            method: s.toolsUpscaleMethod,
            temporal_upsampling: s.toolsUpscaleMedia === 'video'
              && s.toolsUpscaleMethod !== 'h3_regenerate_ic'
              && !isKandinskyVideoSrMethod(s.toolsUpscaleMethod)
              ? s.params.temporal_upsampling || '' : '',
            ...(s.toolsUpscaleMedia === 'image' && isKandinskyImageSrMethod(s.toolsUpscaleMethod)
              ? { custom_settings: { kandinsky_creativity: normalizeKandinskyCreativity(s.params.custom_settings?.kandinsky_creativity) } }
              : {}),
            dlss_intensity: Number(s.params.custom_settings?.dlss_intensity ?? 1),
            dlss_depth: String(s.params.custom_settings?.dlss_depth ?? 'half'),
            dlss_motion: String(s.params.custom_settings?.dlss_motion ?? 'original'),
            workspace: s.activeWorkspace,
            ..._editorOperationSubmission('upscale'),
          })
        : tool === 'film_grain'
          ? await api.submitToolFilmGrain({
              video_path: source,
              intensity: s.filmGrainIntensity,
              saturation: s.filmGrainSaturation,
              workspace: s.activeWorkspace,
              ..._editorOperationSubmission('film_grain'),
            })
          : await api.submitToolRevoice({ video_path: source, voice_ref_paths: refPaths, mode: s.toolsRevoiceMode, workspace: s.activeWorkspace,
              ..._editorOperationSubmission('revoice') })

      set(st => ({
        jobs: st.jobs.map(j => j === newJob ? { ...j, id: result.job_id, status: 'running', message: runningMessage } : j),
      }))

      const pollInterval = setInterval(async () => {
        if (!get().jobs.find(j => j.id === result.job_id)) { clearInterval(pollInterval); return }
        try {
          const status = await api.fetchJobStatus(result.job_id)
          set(st => ({
            jobs: st.jobs.map(j => j.id !== result.job_id ? j : {
              ...j, status: status.status, progress: status.progress / 100,
              step: status.step, totalSteps: status.total_steps,
              phase: status.phase, message: status.message,
              outputFiles: status.output_files, error: status.error, oomInfo: status.oom_info ?? null,
            }),
          }))
          if (status.status === 'running') get().refreshOutputs()
          if (status.status === 'completed') {
            clearInterval(pollInterval)
            set(st => {
              const remaining = st.jobs.filter(j => j.id !== result.job_id)
              return { jobs: remaining, isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued') }
            })
            get().loadOutputs()
          } else if (status.status === 'failed' || status.status === 'cancelled') {
            clearInterval(pollInterval)
            set(st => ({ isGenerating: st.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')) }))
          }
        } catch { /* ignore poll errors */ }
      }, 2000)
    } catch (e) {
      const msg = e instanceof Error
        ? e.message
        : tool === 'upscale'
          ? 'Upscale failed'
          : tool === 'film_grain'
            ? 'Film grain failed'
            : 'Revoice failed'
      _failEditorOperationSubmission(tool, msg)
      set(st => ({
        jobs: st.jobs.map(j => j === newJob ? { ...j, id: j.id || `tool-fail-${Date.now()}`, status: 'failed', message: msg, error: msg } : j),
        isGenerating: st.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
      }))
      console.error(`Tool ${tool} failed:`, msg)
    }
  },
  quickUpscaleClip: async (name, url) => {
    // Point the Tools state at this clip and run an upscale immediately,
    // reusing runTool()'s submit+poll. The Tools panel reflects this clip
    // afterward (harmless — and convenient if the user opens it).
    set({ toolsTool: 'upscale', toolsUpscaleMedia: 'video', toolsSourcePath: name, toolsSourceName: name, toolsSourceUrl: url })
    await get().runTool()
  },
  sendClipToTools: (name, url, tool) => {
    set(tool === 'upscale'
      ? {
          toolsTool: tool,
          toolsUpscaleMedia: 'video',
          studioVideoWorkflow: 'upscale',
          toolsSourcePath: name,
          toolsSourceName: name,
          toolsSourceUrl: url,
        }
      : tool === 'film_grain'
        ? state => ({
            toolsTool: tool,
            toolsUpscaleMedia: 'video',
            studioVideoWorkflow: 'film_grain',
            toolsSourcePath: name,
            toolsSourceName: name,
            toolsSourceUrl: url,
            filmGrainIntensity: state.filmGrainIntensity > 0
              ? state.filmGrainIntensity
              : 0.15,
          })
        : {
            toolsTool: tool,
            audioSubMode: 'revoice',
            toolsSourcePath: name,
            toolsSourceName: name,
            toolsSourceUrl: url,
          })
    get().setGenerationMode('tools')
  },

  // Post-processing defaults (shared for Studio)
  spatialUpsampling: '',
  setSpatialUpsampling: (v) => set({ spatialUpsampling: v }),
  filmGrainIntensity: 0,
  setFilmGrainIntensity: (v) => {
    set({ filmGrainIntensity: v })
    // Persist per mode
    const s = get()
    const mode = s.generationMode
    const updatedSavedParams = {
      ...s.savedParamsPerMode,
      [mode]: {
        num_inference_steps: s.params.num_inference_steps,
        guidance_scale: s.params.guidance_scale,
        resolution: s.params.resolution,
        seed: s.params.seed,
        filmGrainIntensity: v,
        filmGrainSaturation: s.filmGrainSaturation,
      },
    }
    set({ savedParamsPerMode: updatedSavedParams })
  },
  filmGrainSaturation: 0.5,
  setFilmGrainSaturation: (v) => {
    set({ filmGrainSaturation: v })
    const s = get()
    const mode = s.generationMode
    const updatedSavedParams = {
      ...s.savedParamsPerMode,
      [mode]: {
        num_inference_steps: s.params.num_inference_steps,
        guidance_scale: s.params.guidance_scale,
        resolution: s.params.resolution,
        seed: s.params.seed,
        filmGrainIntensity: s.filmGrainIntensity,
        filmGrainSaturation: v,
      },
    }
    set({ savedParamsPerMode: updatedSavedParams })
  },

  // Director-mode post-processing (separate image/video)
  directorImageSpatialUpsampling: '',
  setDirectorImageSpatialUpsampling: (v) => set({ directorImageSpatialUpsampling: v }),
  directorImageFilmGrainIntensity: 0,
  setDirectorImageFilmGrainIntensity: (v) => set({ directorImageFilmGrainIntensity: v }),
  directorImageFilmGrainSaturation: 0.5,
  setDirectorImageFilmGrainSaturation: (v) => set({ directorImageFilmGrainSaturation: v }),
  directorVideoSpatialUpsampling: '',
  setDirectorVideoSpatialUpsampling: (v) => set({ directorVideoSpatialUpsampling: v }),
  directorVideoFilmGrainIntensity: 0,
  setDirectorVideoFilmGrainIntensity: (v) => set({ directorVideoFilmGrainIntensity: v }),
  directorVideoFilmGrainSaturation: 0.5,
  setDirectorVideoFilmGrainSaturation: (v) => set({ directorVideoFilmGrainSaturation: v }),
  directorVideoSelfRefiner: 0,
  setDirectorVideoSelfRefiner: (v) => set({ directorVideoSelfRefiner: v }),
  directorAudioScale: 1.0,
  setDirectorAudioScale: (v) => set({ directorAudioScale: v }),

  audioGuideFilename: null,
  setAudioGuideFilename: (name) => set({ audioGuideFilename: name }),
  audioGuide2Filename: null,
  setAudioGuide2Filename: (name) => set({ audioGuide2Filename: name }),
  ttsSpeakerName1: '',
  ttsSpeakerName2: '',
  ttsSpeakerNamesManual: false,
  setTtsSpeakerName1: (name) => {
    set(s => {
      const voices = [...s.ttsVoices]
      if (voices.length > 0) voices[0] = { ...voices[0], name }
      return { ttsSpeakerName1: name, ttsSpeakerNamesManual: true, ttsVoices: voices }
    })
  },
  setTtsSpeakerName2: (name) => {
    set(s => {
      const voices = [...s.ttsVoices]
      if (voices.length > 1) voices[1] = { ...voices[1], name }
      return { ttsSpeakerName2: name, ttsSpeakerNamesManual: true, ttsVoices: voices }
    })
  },
  _autoParseSpkeakerNames: (text: string, force?: boolean) => {
    // The manual flag prevents auto-parse from clobbering names the user
    // explicitly typed. `force=true` overrides it — used by the enhance
    // button since enhance generates a fresh script whose new names should
    // replace whatever the user had previously set.
    if (!force && get().ttsSpeakerNamesManual) return
    // Match anything before ":" at the start of a line (e.g. "Dr. Mary Jane O'Brien:")
    const matches = text.match(/^(.+?)\s*:/gm)
    if (!matches) return
    const names = [...new Set(matches.map(m => m.replace(/\s*:$/, '').trim()))]
    const voiceCount = get().ttsVoiceCount
    const voices = [...get().ttsVoices]
    // Ensure voices array is big enough
    while (voices.length < voiceCount) {
      voices.push({ name: '', filename: null, path: null })
    }
    for (let i = 0; i < Math.min(names.length, voiceCount); i++) {
      if (!voices[i].characterId) voices[i] = { ...voices[i], name: names[i] }
    }
    set({
      ttsVoices: voices,
      ttsSpeakerName1: voices[0]?.name || names[0] || '',
      ttsSpeakerName2: voices[1]?.name || names[1] || '',
      // Force-call (from enhance) resets the manual flag so subsequent
      // prompt edits can also auto-parse again. Non-force calls preserve
      // the flag (user manually edited a name; keep their state).
      ...(force ? { ttsSpeakerNamesManual: false } : {}),
    })
  },
  // Dynamic multi-speaker (1-6 voices)
  ttsVoiceCount: 0,
  ttsVoices: [],
  setTtsVoiceCount: (count) => {
    count = Math.max(0, Math.min(ttsVoiceLimit(get().modelOptions), Math.floor(count) || 0))
    const prevCount = get().ttsVoiceCount
    const current = get().ttsVoices
    const voices = [...current]
    while (voices.length < count) {
      voices.push({ name: '', filename: null, path: null })
    }
    // Match reference roles, since required-reference models omit text-only
    // from their choices and IndexTTS distinguishes emotion from dialogue.
    const audioType = ttsAudioModeForCount(count, get().modelOptions, String(get().params.audio_prompt_type || ''))
    set(s => ({
      ttsVoiceCount: count,
      ttsVoices: voices.slice(0, count),
      audioGuideFilename: count > 0 ? voices[0]?.filename || null : null,
      audioGuide2Filename: count > 1 ? voices[1]?.filename || null : null,
      ttsSpeakerName1: count > 0 ? voices[0]?.name || '' : '',
      ttsSpeakerName2: count > 1 ? voices[1]?.name || '' : '',
      params: { ...s.params, ...ttsVoicePaths(voices, count), audio_prompt_type: audioType + ((s.params.audio_prompt_type as string || '').replace(/[^NV]/g, '')) },
    }))
    // If user added voices to an existing prompt (e.g. typed/pasted a
    // dialogue script first, THEN added voice slots), parse the names
    // from the prompt and populate the voice fields. setParam's auto-parse
    // only fires when the prompt CHANGES — without this, growing the slot
    // count after the prompt is set leaves names un-populated. Use
    // force=true so the manual flag (which may have been set by an earlier
    // name edit or by settings restore) doesn't suppress the parse —
    // adding voices is an explicit mode-change action that should re-derive
    // names from the current prompt.
    if (count > prevCount) {
      const prompt = get().params.prompt
      if (typeof prompt === 'string' && prompt.trim()) {
        get()._autoParseSpkeakerNames(prompt, true)
      }
    }
  },
  setTtsVoiceName: (index, name) => {
    set(s => {
      const voices = [...s.ttsVoices]
      if (index < voices.length) voices[index] = { ...voices[index], name }
      return {
        ttsVoices: voices,
        ttsSpeakerNamesManual: true,
        // Keep legacy fields in sync
        ...(index === 0 ? { ttsSpeakerName1: name } : {}),
        ...(index === 1 ? { ttsSpeakerName2: name } : {}),
      }
    })
  },
  setTtsVoiceFile: (index, filename, path) => {
    set(s => {
      const voices = [...s.ttsVoices]
      if (index < 0 || index >= s.ttsVoiceCount) return {}
      voices[index] = { ...voices[index], filename, path, characterId: undefined, characterName: undefined }
      return {
        ttsVoices: voices,
        params: { ...s.params, ...ttsVoicePaths(voices, s.ttsVoiceCount) },
        // Keep legacy fields in sync
        ...(index === 0 ? { audioGuideFilename: filename } : {}),
        ...(index === 1 ? { audioGuide2Filename: filename } : {}),
      }
    })
  },
  setTtsVoiceCharacter: (index, character) => {
    if (!character.voice?.path) throw new Error(`${character.name} has no saved voice reference.`)
    if (index < 0 || index >= ttsVoiceLimit(get().modelOptions)) throw new Error('This model has no available voice slot.')
    if (index >= get().ttsVoiceCount) get().setTtsVoiceCount(index + 1)
    set(s => {
      const voices = [...s.ttsVoices]
      voices[index] = {
        name: character.name, filename: character.voice!.filename, path: character.voice!.path,
        characterId: character.id, characterName: character.name,
      }
      return {
        ttsVoices: voices,
        ttsSpeakerNamesManual: true,
        ttsSpeakerName1: voices[0]?.name || '',
        ttsSpeakerName2: voices[1]?.name || '',
        audioGuideFilename: voices[0]?.filename || null,
        audioGuide2Filename: voices[1]?.filename || null,
        params: { ...s.params, ...ttsVoicePaths(voices, s.ttsVoiceCount) },
      }
    })
  },
  addTtsVoice: () => {
    const count = get().ttsVoiceCount
    // Respect declared limits and the model's reference capabilities.
    const maxVoiceCount = ttsVoiceLimit(get().modelOptions)
    if (count >= maxVoiceCount) return
    get().setTtsVoiceCount(count + 1)
  },
  removeTtsVoice: (index) => {
    set(s => {
      if (index < 0 || index >= s.ttsVoiceCount) return {}
      const voices = s.ttsVoices.slice(0, s.ttsVoiceCount).filter((_, i) => i !== index)
      const newCount = Math.max(0, s.ttsVoiceCount - 1)
      // Same model-aware mapping as setTtsVoiceCount above.
      const audioType = ttsAudioModeForCount(newCount, s.modelOptions, String(s.params.audio_prompt_type || ''))
      return {
        ttsVoices: voices,
        ttsVoiceCount: newCount,
        ttsSpeakerName1: voices[0]?.name || '',
        ttsSpeakerName2: voices[1]?.name || '',
        audioGuideFilename: voices[0]?.filename || null,
        audioGuide2Filename: voices[1]?.filename || null,
        params: { ...s.params, ...ttsVoicePaths(voices, newCount), audio_prompt_type: audioType + ((s.params.audio_prompt_type as string || '').replace(/[^NV]/g, '')) },
      }
    })
  },

  // Multi-clip state
  clips: [],
  singlePromptMode: false,
  setClipPrompt: (index, prompt) => {
    const clips = [...get().clips]
    if (clips[index]) {
      clips[index] = { ...clips[index], prompt }
      set({ clips })
    }
  },
  setClipStartImage: (index, file) => {
    const clips = [...get().clips]
    if (clips[index]) {
      clips[index] = { ...clips[index], startImage: file }
      set({ clips })
    }
  },
  setSinglePromptMode: (v) => set({ singlePromptMode: v }),
  syncClipCount: () => {
    const { params, durationSeconds, slidingWindowSeconds, slidingWindowOverlap, modelOptions } = get()
    if (params.image_mode !== 2) return
    const fps = modelOptions?.fps ?? 16
    const overlapSeconds = slidingWindowOverlap / fps
    const effectiveWindow = slidingWindowSeconds - overlapSeconds
    const count = effectiveWindow > 0
      ? Math.max(1, Math.ceil((durationSeconds - overlapSeconds) / effectiveWindow))
      : Math.max(1, Math.ceil(durationSeconds / slidingWindowSeconds))
    const current = get().clips
    if (count === current.length) return
    if (count > current.length) {
      const newClips = [...current]
      for (let i = current.length; i < count; i++) {
        newClips.push({ prompt: '', startImage: null, startImagePath: null, endImage: null, endImagePath: null })
      }
      set({ clips: newClips })
    } else {
      set({ clips: current.slice(0, count) })
    }
  },

  jobs: [],
  isGenerating: false,

  startGeneration: async (submissionMode = 'now') => {
    let state = get()
    if (state.generationMode === 'video' && state.studioVideoWorkflow === 'titles') return
    const primaryStudioCreate = (
      state.generationMode === 'video'
      && ['frames', 'references', 'avatar'].includes(state.studioVideoWorkflow)
      && Number(state.params.image_mode) === 0
    )
    if (primaryStudioCreate) {
      state.reconcileStudioVideoCreateRoute('Inputs changed')
      state = get()
    }

    const usesModel = state.generationMode !== 'tools'
      && !(state.generationMode === 'audio' && ['mixer', 'revoice'].includes(state.audioSubMode))
    const selectedMatureModel = state.models.find(model => model.model_type === state.params.model_type)?.nsfw_only
    if (usesModel && ((!state.servicesConfig?.nsfw_mode && selectedMatureModel)
      || !isModelEnabledInScope(state.params.model_type, state.enabledModels, state.modelVisibilityOverrides, getModelVisibilityScope(state)))) {
      set({ promptEnhanceError: 'Enable or select a model for this mode using Manage models.' })
      return
    }

    // Auto routing changes model_type synchronously, while its model-options
    // request completes in the background. If Generate is clicked immediately
    // after adding a frame or character, wait for the matching options instead
    // of submitting the new model with the previous model's frame/VRAM rules.
    const selectedModelType = String(state.params.model_type || '')
    if (
      selectedModelType
      && state.modelOptions?.model_type !== selectedModelType
      && !sfxModelTypes.has(selectedModelType)
    ) {
      await state.loadModelOptions(selectedModelType)
      state = get()
      if (state.modelOptions?.model_type !== selectedModelType) {
        set({ promptEnhanceError: 'The selected video model is still loading. Try Generate again in a moment.' })
        return
      }
    }

    const selectedModelDefinition = state.models.find(
      model => model.model_type === state.params.model_type,
    )
    if (state.generationMode === 'video' && state.studioVideoWorkflow !== 'avatar'
      && isLongCatAvatarModel(selectedModelDefinition)) {
      set({ promptEnhanceError: 'Choose a video model for this workflow. LongCat Avatar uses the Avatar workflow.' })
      return
    }
    const activeCreateInput = primaryStudioCreate
      ? _studioCreateInputState(state)
      : null
    const activeCreateRoute = primaryStudioCreate
      ? state.studioVideoEffectiveCreateRoute
      : null
    if (
      activeCreateInput
      && !modelSupportsStudioVideoMediaIntent(selectedModelDefinition, activeCreateInput)
    ) {
      set({
        promptEnhanceError: activeCreateInput.conflict
          ? 'Fixed start/end/keyframes cannot be combined with Omni references. Remove one of those input roles to continue.'
          : activeCreateRoute === 'avatar' ? 'Enable or select a LongCat Avatar model.'
            : `No enabled model can use the current ${activeCreateRoute === 'omni' ? 'reference' : activeCreateRoute === 'guided' ? 'frame-guided' : activeCreateRoute === 'audio' ? 'audio-driven' : 'text'} inputs.`,
      })
      return
    }

    const hasGuidedCreateInput = Boolean(
      state.startImage
      || state.endImage
      || state.params.image_start
      || state.params.image_end
      || state.imageRefs.length
      || (
        Array.isArray(state.params.image_refs)
        && state.params.image_refs.length
        && state.params.frames_positions
      )
    )
    if (primaryStudioCreate && state.studioVideoWorkflow === 'avatar') {
      const error = studioAvatarInputError(state)
      if (error) { set({ promptEnhanceError: error }); return }
    }
    if (activeCreateRoute === 'guided' && !hasGuidedCreateInput) {
      set({ promptEnhanceError: 'Guided video needs a start frame, end frame, or timed frame.' })
      return
    }
    const omniReferences = state.params.minimax_h3_references ?? []
    if (
      activeCreateRoute === 'omni'
      && omniReferences.length === 0
    ) {
      set({ promptEnhanceError: 'Omni needs at least one character, image, video, or audio reference.' })
      return
    }

    const selectedModelIsOmni = _isOmniVideoModel(selectedModelDefinition)
    const architecture = String(
      state.modelOptions?.architecture
      || selectedModelDefinition?.architecture
      || '',
    )
    const isH3PromptModel = architecture.startsWith('minimax_h3')
    const isOmniPromptModel = isH3PromptModel && (
      activeCreateRoute === 'omni'
      || state.modelOptions?.omni_reference === true
      || selectedModelIsOmni
    )
    // Freeze the Studio configuration at click time. This matters for the
    // split Add to Queue action: later UI edits must belong to a new job.
    state = {...state, params: structuredClone(state.params), h3WindowPlan: structuredClone(state.h3WindowPlan)}
    if (state.params._prompt_enhancement?.enhanced_prompt !== state.params.prompt) {
      // Recipes/defaults can replace the prompt without using setParam.
      // Never label an unrelated later brief with an earlier source.
      delete state.params._prompt_enhancement
    }
    const deferredEnhance = shouldEnhanceOnGeneration(state)
    const clearCapturedEnhancement = () => {
      if (canEnhanceOnGeneration(state)) set(s => s.enhanceOnGenerationRevision === state.enhanceOnGenerationRevision
        ? {enhanceOnGeneration: null, enhanceOnGenerationRevision: s.enhanceOnGenerationRevision + 1} : {})
    }
    const holdForQueue = submissionMode === 'queue'
    const queueSupported = (
      state.generationMode !== 'avatar'
      && !(
        state.generationMode === 'video'
        && Number(state.params.image_mode) === 4
      )
    )
    if (holdForQueue && !queueSupported) {
      console.warn('Add to Queue is not available for this specialized edit workflow yet.')
      return
    }

    // Validate: i2v-only models require a start image — Video mode only.
    // Edit sub-modes supply their own source media and validate in their
    // own branches (Recast runs the i2v-only SCAIL-2 against a source
    // video + reference image; this guard silently ate its clicks).
    const isI2vOnly = selectedModelDefinition
      ? selectedModelDefinition.is_i2v && !selectedModelDefinition.is_t2v
      : state.modelOptions?.i2v_class && !state.modelOptions?.t2v_class
    const isOmniReference = isOmniPromptModel
    const isH3Model = architecture.startsWith('minimax_h3')
    const isPikaFlex = state.modelOptions?.minimax_h3_pika_flex === true
    const pikaSinglePassBackend = isPikaFlexSinglePass(state.modelOptions)
    const isLtxSequenceModel = state.modelOptions?.multi_window_sequence_controls === true
    const hasStartImage = state.startImage || state.params.image_start
    const hasMultiClipImages = state.clips.some(c => c.startImage || c.startImagePath)
    if (state.generationMode === 'video' && isI2vOnly && !isOmniReference && !hasStartImage && !hasMultiClipImages) {
      console.error('This model requires a start image')
      // Could show a toast/notification here in the future
      return
    }
    if (
      state.generationMode === 'video'
      && isOmniReference
      && !omniReferences.some(reference => reference.type === 'image' || reference.type === 'video')
    ) {
      console.error('MiniMax H3 Omni Reference needs at least one image or video reference')
      return
    }

    // ── Video mode: Blend ──────────────────────────────────────────
    if (state.generationMode === 'video' && (state.params.image_mode as number) === 4) {
      if (!state.blendClipAPath || !state.blendClipBPath) return
      const prompt = (state.params.prompt as string || '').trim()

      const newJob: GenerationJob = {
        id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
        phase: '', message: 'Submitting blend...', outputFiles: [], error: null, oomInfo: null,
      }
      set(s => ({ isGenerating: true, jobs: [newJob, ...s.jobs] }))

      try {
        const result = await api.submitBlend({
          clip_a_path: state.blendClipAPath,
          clip_b_path: state.blendClipBPath,
          prompt: prompt || 'smooth natural transition between the two clips',
          model_type: state.params.model_type as string,
          blend_mode: state.blendMode,
          overlap_sec: state.blendOverlapSec,
          // Blend-specific tuning knobs (exposed in BlendControls sliders)
          motion_prefix_sec: state.blendMotionPrefixSec,
          motion_suffix_sec: state.blendMotionSuffixSec,
          input_video_strength: state.blendAnchorStrength,
          seed: (state.params.seed as number) ?? -1,
          activated_loras: (state.params.activated_loras as string[]) || [],
          loras_multipliers: (state.params.loras_multipliers as string) || '',
          workspace: state.activeWorkspace,
          // Pass the full Studio params so the backend can inherit the user's
          // progressive_pipeline / num_inference_steps / guidance_scale /
          // negative_prompt settings, matching what a manual SE generation
          // would have used. Blend-specific fields (image_start/end, video_length,
          // resolution, image_prompt_type) are overridden server-side.
          base_params: state.params as unknown as Record<string, unknown>,
        })

        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: result.job_id, status: 'running', message: 'Blending...' } : j),
        }))

        const pollInterval = setInterval(async () => {
          if (!get().jobs.find(j => j.id === result.job_id)) { clearInterval(pollInterval); return }
          try {
            const status = await api.fetchJobStatus(result.job_id)
            set(s => ({
              jobs: s.jobs.map(j => j.id !== result.job_id ? j : {
                ...j, status: status.status, progress: status.progress / 100,
                step: status.step, totalSteps: status.total_steps,
                phase: status.phase, message: status.message,
                outputFiles: status.output_files, error: status.error, oomInfo: status.oom_info ?? null,
              }),
            }))
            if (status.status === 'running') get().refreshOutputs()
            if (status.status === 'completed') {
              clearInterval(pollInterval)
              set(s => {
                const remaining = s.jobs.filter(j => j.id !== result.job_id)
                return {
                  jobs: remaining,
                  isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
                }
              })
              get().loadOutputs()
            } else if (status.status === 'failed' || status.status === 'cancelled') {
              clearInterval(pollInterval)
              // Keep the failed/cancelled job in the queue so its placeholder
              // stays visible with the error message — user dismisses via X.
              set(s => ({
                isGenerating: s.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')),
              }))
            }
          } catch { /* ignore poll errors */ }
        }, 2000)
      } catch (e) {
        const msg = e instanceof Error ? e.message : 'Blend failed'
        // Submit itself failed (pre-queue). Convert the placeholder to a
        // failed state in place so the user sees what went wrong instead of
        // the tile silently disappearing.
        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: j.id || `submit-fail-${Date.now()}`, status: 'failed', message: msg, error: msg } : j),
          isGenerating: s.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
        }))
        console.error('Blend failed:', msg)
      }
      return
    }

    // ── Edit mode: Outpaint ────────────────────────────────────────
    if (state.generationMode === 'avatar' && state.editSubMode === 'outpaint') {
      if (!state.editVideoPath) return
      const prompt = (state.params.prompt as string || '').trim()

      // Resolve source pixel dimensions from the loaded video metadata.
      // We need them to convert the canvas-relative video box into absolute
      // pad_top/bottom/left/right pixel values that the server expects.
      const srcRes = state.editVideoResolution || ''
      const [srcWStr, srcHStr] = srcRes.split('x')
      const srcW = parseInt(srcWStr) || 0
      const srcH = parseInt(srcHStr) || 0
      if (srcW <= 0 || srcH <= 0) {
        console.error('Outpaint: source dimensions unknown')
        return
      }

      // Resolve canvas dimensions in source-pixel-space from the chosen aspect.
      // Canvas is grown so the source fits inside without cropping; pure
      // letterbox math.
      const aspect = state.outpaintAspect
      let canvasW = srcW, canvasH = srcH
      if (aspect !== 'source') {
        const [aw, ah] = aspect.split(':').map(Number)
        const target = aw / ah
        const srcRatio = srcW / srcH
        if (srcRatio > target) {
          canvasW = srcW
          canvasH = Math.round(srcW / target)
        } else {
          canvasH = srcH
          canvasW = Math.round(srcH * target)
        }
      }

      // The video box is canvas-relative (0–1). Convert to pixel pads.
      const box = state.outpaintVideoBox
      const videoX = Math.round(box.x * canvasW)
      const videoY = Math.round(box.y * canvasH)
      const videoW = Math.round(box.w * canvasW)
      const videoH = Math.round(box.h * canvasH)
      const padTop = Math.max(0, videoY)
      const padLeft = Math.max(0, videoX)
      const padBottom = Math.max(0, canvasH - videoY - videoH)
      const padRight = Math.max(0, canvasW - videoX - videoW)
      const totalPad = padTop + padBottom + padLeft + padRight
      if (totalPad === 0) return

      // Mirror the computed pads to outpaintPadding so metadata sidecars
      // and any older read paths still see the values.
      set({ outpaintPadding: { top: padTop, bottom: padBottom, left: padLeft, right: padRight } })

      // Optional film-strip trim: only send if user picked a non-trivial range.
      const trimStart = state.outpaintTrimStart || 0
      const trimEnd = state.outpaintTrimEnd || 0
      const sendTrim = trimEnd > trimStart && trimEnd > 0.05

      const newJob: GenerationJob = {
        id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
        phase: '', message: 'Submitting outpaint...', outputFiles: [], error: null, oomInfo: null,
      }
      set(s => ({ isGenerating: true, jobs: [newJob, ...s.jobs] }))

      // Sliding window size: the Advanced Settings slider stores seconds.
      // Convert to frames using the loaded model's fps so the same value
      // round-trips between video and outpaint modes. Falls back to 25
      // (LTX-2 22B's native rate) if modelOptions hasn't loaded yet.
      const fps = (state.modelOptions?.fps as number) || 25
      const windowFrames = Math.max(1, Math.round(state.slidingWindowSeconds * fps))
      const overlapFrames = state.slidingWindowOverlap || 9

      try {
        const result = await api.submitOutpaint({
          video_path: state.editVideoPath,
          prompt: prompt || 'extend the scene naturally',
          model_type: state.params.model_type as string,
          pad_top: padTop,
          pad_bottom: padBottom,
          pad_left: padLeft,
          pad_right: padRight,
          outpaint_aspect: state.outpaintAspect,
          resolution_preset: state.outpaintResolutionPreset,
          source_preservation: 1.0,
          outpaint_lora_strength: 1.0,
          mask_preserving_outpaint: state.outpaintMaskPreserving,
          preserve_source_audio: state.outpaintPreserveSourceAudio,
          lock_source_pixels: false,
          trim_window_smear: state.outpaintTrimSmear,
          sliding_window_size: windowFrames,
          sliding_window_overlap: overlapFrames,
          ...(sendTrim ? { start_time: trimStart, end_time: trimEnd } : {}),
          num_inference_steps: (state.params.num_inference_steps as number) ?? undefined,
          guidance_scale: (state.params.guidance_scale as number) ?? undefined,
          negative_prompt: (state.params.negative_prompt as string) || undefined,
          seed: (state.params.seed as number) ?? -1,
          activated_loras: (state.params.activated_loras as string[]) || [],
          loras_multipliers: (state.params.loras_multipliers as string) || '',
          workspace: state.activeWorkspace,
          ..._editorOperationSubmission('outpaint'),
        })

        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: result.job_id, status: 'running', message: 'Outpainting...' } : j),
        }))

        const pollInterval = setInterval(async () => {
          if (!get().jobs.find(j => j.id === result.job_id)) { clearInterval(pollInterval); return }
          try {
            const status = await api.fetchJobStatus(result.job_id)
            set(s => ({
              jobs: s.jobs.map(j => j.id !== result.job_id ? j : {
                ...j, status: status.status, progress: status.progress / 100,
                step: status.step, totalSteps: status.total_steps,
                phase: status.phase, message: status.message,
                outputFiles: status.output_files, error: status.error, oomInfo: status.oom_info ?? null,
              }),
            }))
            if (status.status === 'running') get().refreshOutputs()
            if (status.status === 'completed') {
              clearInterval(pollInterval)
              set(s => {
                const remaining = s.jobs.filter(j => j.id !== result.job_id)
                return {
                  jobs: remaining,
                  isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
                }
              })
              get().loadOutputs()
            } else if (status.status === 'failed' || status.status === 'cancelled') {
              clearInterval(pollInterval)
              // Keep the failed/cancelled job in the queue so its placeholder
              // stays visible with the error message — user dismisses via X.
              set(s => ({
                isGenerating: s.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')),
              }))
            }
          } catch { /* ignore poll errors */ }
        }, 2000)
      } catch (e) {
        const msg = e instanceof Error ? e.message : 'Outpaint failed'
        _failEditorOperationSubmission('outpaint', msg)
        // Submit itself failed (pre-queue). Convert the placeholder to a
        // failed state in place so the user sees what went wrong instead of
        // the tile silently disappearing.
        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: j.id || `submit-fail-${Date.now()}`, status: 'failed', message: msg, error: msg } : j),
          isGenerating: s.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
        }))
        console.error('Outpaint failed:', msg)
      }
      return
    }

    // ── Edit mode: Recast (SCAIL-2 Replace) ─────────────────────
    // Standalone branch: the prompt is OPTIONAL here (the server has a
    // sensible default), unlike the shared edit block below which
    // hard-requires one.
    // Repaint is the easy front door to the proven Studio Video/Frames
    // SCAIL-2 Animate path: an edited first frame defines the finished look
    // while the source video supplies motion and camera movement.
    if (state.generationMode === 'avatar' && state.editSubMode === 'restyle'
      && selectedModelType !== 'viggle_remake_edit') {
      if (!state.editVideoPath || !state.editRepaintFramePath) return
      const repaintMappings = state.editRepaintMappings.slice(0, 5)
      if (repaintMappings.some(mapping => !mapping.source.trim() || !mapping.target.trim())) return
      const promptText = ((state.params.prompt as string) || '').trim()
      const newJob: GenerationJob = {
        id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
        phase: '', message: 'Submitting repaint...', outputFiles: [], error: null, oomInfo: null,
      }
      set(s => ({ isGenerating: true, jobs: [newJob, ...s.jobs] }))

      try {
        const repaintModel = (state.params.model_type as string) || ''
        const repaintIsScail2 = repaintModel === 'scail2_14B_fast' || repaintModel === 'scail2_14B'
        const result = await api.submitRepaint({
          video_path: state.editVideoPath,
          target_frame_path: state.editRepaintFramePath,
          region_mappings: repaintMappings.map(mapping => ({
            id: mapping.id,
            source: mapping.source.trim(),
            target: mapping.target.trim(),
          })),
          ...(promptText ? { prompt: promptText } : {}),
          resolution_profile: state.editRepaintResolutionProfile,
          ...(repaintIsScail2 ? {
            model_type: repaintModel,
            num_inference_steps: (state.params.num_inference_steps as number) ?? undefined,
            ...(repaintModel === 'scail2_14B' ? {
              guidance_scale: (state.params.guidance_scale as number) ?? undefined,
            } : {}),
          } : {}),
          start_time: state.editStartTime,
          end_time: state.editEndTime,
          seed: (state.params.seed as number) ?? -1,
          negative_prompt: (state.params.negative_prompt as string) || '',
          activated_loras: (state.params.activated_loras as string[]) || [],
          loras_multipliers: (state.params.loras_multipliers as string) || '',
          workspace: state.activeWorkspace,
          ..._editorOperationSubmission('repaint'),
        })

        set(s => ({
          jobs: s.jobs.map(j => j === newJob
            ? { ...j, id: result.job_id, status: 'running', message: 'Queued...' }
            : j),
        }))

        const pollInterval = setInterval(async () => {
          if (!get().jobs.find(j => j.id === result.job_id)) {
            clearInterval(pollInterval)
            return
          }
          try {
            const status = await api.fetchJobStatus(result.job_id)
            set(s => ({
              jobs: s.jobs.map(j => j.id !== result.job_id ? j : {
                ...j,
                status: status.status,
                progress: status.progress / 100,
                step: status.step,
                totalSteps: status.total_steps,
                phase: status.phase,
                message: status.message,
                outputFiles: status.output_files,
                error: status.error,
                oomInfo: status.oom_info ?? null,
              }),
            }))
            if (status.status === 'running') get().refreshOutputs()
            if (status.status === 'completed') {
              clearInterval(pollInterval)
              set(s => {
                const remaining = s.jobs.filter(j => j.id !== result.job_id)
                return {
                  jobs: remaining,
                  isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
                }
              })
              get().loadOutputs()
            } else if (status.status === 'failed' || status.status === 'cancelled') {
              clearInterval(pollInterval)
              set(s => ({
                isGenerating: s.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')),
              }))
            }
          } catch { /* ignore poll errors */ }
        }, 2000)
      } catch (e) {
        const msg = e instanceof Error ? e.message : 'Repaint failed'
        _failEditorOperationSubmission('repaint', msg)
        set(s => ({
          jobs: s.jobs.map(j => j === newJob
            ? { ...j, id: j.id || `submit-fail-${Date.now()}`, status: 'failed', message: msg, error: msg }
            : j),
          isGenerating: s.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
        }))
        console.error('Repaint failed:', msg)
      }
      return
    }

    if (state.generationMode === 'avatar' && state.editSubMode === 'recast'
      && remakeEditSubMode(selectedModelType) !== 'recast') {
      const recastMappings = state.editRecastMappings.slice(0, 5)
      if (
        !state.editVideoPath
        || recastMappings.length === 0
        || recastMappings.some(mapping => !mapping.target.trim() || !mapping.refPath)
      ) return
      const promptText = ((state.params.prompt as string) || '').trim()

      const newJob: GenerationJob = {
        id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
        phase: '', message: 'Submitting recast...', outputFiles: [], error: null, oomInfo: null,
      }
      set(s => ({ isGenerating: true, jobs: [newJob, ...s.jobs] }))

      try {
        // Honor the selector's Recast SCAIL-2 choice (dedicated Fast vs
        // native base). Guard on
        // architecture so a stale LTX model_type can never reach the
        // recast endpoint — the server then falls back to Fast.
        const recastModel = (state.params.model_type as string) || ''
        const recastIsScail2 = state.models.find(m => m.model_type === recastModel)?.architecture === 'scail2_14B'
        const result = await api.submitRecast({
          video_path: state.editVideoPath,
          // Legacy fields remain populated for old sidecars/API clients, while
          // the explicit cards provide deterministic target/color assignment.
          ref_image_path: recastMappings[0].refPath,
          target: recastMappings[0].target || 'person',
          person_count: recastMappings.length,
          reference_aligned_to_source: recastMappings[0].referenceAlignedToSource,
          character_mappings: recastMappings.map(mapping => ({
            id: mapping.id,
            target: mapping.target.trim(),
            ref_image_path: mapping.refPath,
            additional_ref_image_paths: mapping.additionalRefs
              .map(reference => reference.path)
              .filter(Boolean),
            reference_aligned_to_source: mapping.referenceAlignedToSource,
          })),
          // Simplified Recast recipe: identity preparation and native
          // bystander preservation are automatic; prompt rewriting and the
          // seam-prone post-composite remain off. The backend still accepts
          // all legacy fields for saved/API callers.
          isolate_reference: true,
          auto_face_detail: true,
          enhance_prompt: false,
          protect_bystanders: false,
          preserve_bystanders: true,
          use_relighting: state.editRecastUseRelighting,
          resolution_profile: state.editRecastResolutionProfile,
          ...(promptText ? { prompt: promptText } : {}),
          ...(recastIsScail2 ? {
            model_type: recastModel,
            num_inference_steps: (state.params.num_inference_steps as number) ?? undefined,
            ...(recastModel === 'scail2_14B' ? {
              guidance_scale: (state.params.guidance_scale as number) ?? undefined,
            } : {}),
          } : {}),
          start_time: state.editStartTime,
          end_time: state.editEndTime,
          seed: (state.params.seed as number) ?? -1,
          negative_prompt: (state.params.negative_prompt as string) || '',
          activated_loras: (state.params.activated_loras as string[]) || [],
          loras_multipliers: (state.params.loras_multipliers as string) || '',
          workspace: state.activeWorkspace,
          ..._editorOperationSubmission('recast'),
        })

        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: result.job_id, status: 'running', message: 'Queued...' } : j),
        }))

        const pollInterval = setInterval(async () => {
          if (!get().jobs.find(j => j.id === result.job_id)) { clearInterval(pollInterval); return }
          try {
            const status = await api.fetchJobStatus(result.job_id)
            set(s => ({
              jobs: s.jobs.map(j => j.id !== result.job_id ? j : {
                ...j, status: status.status, progress: status.progress / 100,
                step: status.step, totalSteps: status.total_steps,
                phase: status.phase, message: status.message,
                outputFiles: status.output_files, error: status.error, oomInfo: status.oom_info ?? null,
              }),
            }))
            if (status.status === 'running') get().refreshOutputs()
            if (status.status === 'completed') {
              clearInterval(pollInterval)
              set(s => {
                const remaining = s.jobs.filter(j => j.id !== result.job_id)
                return {
                  jobs: remaining,
                  isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
                }
              })
              get().loadOutputs()
            } else if (status.status === 'failed' || status.status === 'cancelled') {
              clearInterval(pollInterval)
              set(s => ({
                isGenerating: s.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')),
              }))
            }
          } catch { /* ignore poll errors */ }
        }, 2000)
      } catch (e) {
        const msg = e instanceof Error ? e.message : 'Recast failed'
        _failEditorOperationSubmission('recast', msg)
        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: j.id || `submit-fail-${Date.now()}`, status: 'failed', message: msg, error: msg } : j),
          isGenerating: s.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
        }))
        console.error('Recast failed:', msg)
      }
      return
    }

    // ── Edit mode: Retake / Inpaint / Edit Anything ─────────────
    if (state.generationMode === 'avatar'
      && (state.editSubMode === 'retake' || state.editSubMode === 'inpaint' || state.editSubMode === 'edit_anything')
      && remakeEditSubMode(selectedModelType) === null) {
      if (!state.editVideoPath) return
      const prompt = (state.params.prompt as string || '').trim()
      if (!prompt) return

      const newJob: GenerationJob = {
        id: '', status: 'queued', progress: 0, step: 0, totalSteps: 0,
        phase: '', message: 'Submitting...', outputFiles: [], error: null, oomInfo: null,
      }
      set(s => ({ isGenerating: true, jobs: [newJob, ...s.jobs] }))

      try {
        let result: { job_id: string }
        if (state.editSubMode === 'edit_anything') {
          result = await api.submitEditAnything({
            video_path: state.editVideoPath,
            prompt,
            model_type: state.params.model_type as string,
            start_time: state.editStartTime,
            end_time: state.editEndTime,
            lora_strength: state.editAnythingLoraStrength,
            retake_strength: state.editRetakeStrength,
            seed: (state.params.seed as number) ?? -1,
            // Edit Anything LoRA card: start with CFG=1 on distilled; raise
            // only if the edit is too weak. We route the user's global CFG
            // slider through so they can experiment.
            guidance_scale: (state.params.guidance_scale as number) ?? 1.0,
            num_inference_steps: (state.params.num_inference_steps as number) ?? 8,
            negative_prompt: (state.params.negative_prompt as string) || '',
            activated_loras: (state.params.activated_loras as string[]) || [],
            loras_multipliers: (state.params.loras_multipliers as string) || '',
            workspace: state.activeWorkspace,
            // Optional boundary anchors. Empty values mean "use source
            // frames" (today's auto-extract behavior); ltx2.py treats
            // missing/null/empty path as "fall back to source".
            ...(state.editAnythingStartAnchor ? { start_anchor_path: state.editAnythingStartAnchor } : {}),
            ...(state.editAnythingEndAnchor ? { end_anchor_path: state.editAnythingEndAnchor } : {}),
            ..._editorOperationSubmission('edit_anything'),
          })
        } else if (state.editSubMode === 'inpaint') {
          result = await api.submitInpaint({
            video_path: state.editVideoPath,
            description: prompt,
            sam_target: state.editSamTarget || undefined,
            invert_mask: state.editInvertMask || undefined,
            start_time: state.editStartTime,
            end_time: state.editEndTime,
            model_type: state.params.model_type as string,
            seed: (state.params.seed as number) ?? -1,
            // Inpaint needs CFG > 1.0 to make the prompt actually influence
            // the masked region. The edit-specific editPromptStrength slider
            // (default 3.5) drives this; the global params.guidance_scale is
            // fine for normal generation but would silently default to 1.0
            // and silently break inpaint.
            guidance_scale: state.editPromptStrength,
            retake_strength: state.editRetakeStrength,
            num_inference_steps: (state.params.num_inference_steps as number) ?? 8,
            negative_prompt: (state.params.negative_prompt as string) || '',
            resolution: (state.params.resolution as string) || '',
            activated_loras: (state.params.activated_loras as string[]) || [],
            loras_multipliers: (state.params.loras_multipliers as string) || '',
            masks_path: state.editMasksPath || undefined,
            workspace: state.activeWorkspace,
          })
        } else {
          result = await api.submitRetake({
            video_path: state.editVideoPath,
            start_time: state.editStartTime,
            end_time: state.editEndTime,
            prompt,
            model_type: state.params.model_type as string,
            retake_strength: state.editRetakeStrength,
            retake_engine: state.editRetakeEngine,
            regenerate_audio: state.editRegenerateAudio,
            seed: (state.params.seed as number) ?? -1,
            // Retake also benefits from CFG > 1.0 when the user provides a
            // prompt that should drive the regenerated region (e.g. new
            // outfit, different style). Previously stuck at 1.0 via
            // params.guidance_scale fallback — same silent bug as inpaint.
            guidance_scale: state.editPromptStrength,
            num_inference_steps: (state.params.num_inference_steps as number) ?? 8,
            negative_prompt: (state.params.negative_prompt as string) || '',
            resolution: (state.params.resolution as string) || '',
            activated_loras: (state.params.activated_loras as string[]) || [],
            loras_multipliers: (state.params.loras_multipliers as string) || '',
            workspace: state.activeWorkspace,
            ..._editorOperationSubmission('retake'),
          })
        }

        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: result.job_id, status: 'running', message: 'Queued...' } : j),
        }))

        // Standard job polling (same as regular generation)
        const pollInterval = setInterval(async () => {
          if (!get().jobs.find(j => j.id === result.job_id)) { clearInterval(pollInterval); return }
          try {
            const status = await api.fetchJobStatus(result.job_id)
            set(s => ({
              jobs: s.jobs.map(j => j.id !== result.job_id ? j : {
                ...j, status: status.status, progress: status.progress / 100,
                step: status.step, totalSteps: status.total_steps,
                phase: status.phase, message: status.message,
                outputFiles: status.output_files, error: status.error, oomInfo: status.oom_info ?? null,
              }),
            }))
            if (status.status === 'running') get().refreshOutputs()
            if (status.status === 'completed') {
              clearInterval(pollInterval)
              set(s => {
                const remaining = s.jobs.filter(j => j.id !== result.job_id)
                return {
                  jobs: remaining,
                  isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
                }
              })
              get().loadOutputs()
            } else if (status.status === 'failed' || status.status === 'cancelled') {
              clearInterval(pollInterval)
              // Keep the failed/cancelled job in the queue so its placeholder
              // stays visible with the error message — user dismisses via X.
              set(s => ({
                isGenerating: s.jobs.some(j => j.id !== result.job_id && (j.status === 'running' || j.status === 'queued')),
              }))
            }
          } catch { /* ignore poll errors */ }
        }, 2000)
      } catch (e) {
        const msg = e instanceof Error ? e.message : 'Generation failed'
        if (state.editSubMode === 'edit_anything' || state.editSubMode === 'retake') {
          _failEditorOperationSubmission(state.editSubMode, msg)
        }
        // Submit itself failed (pre-queue). Convert the placeholder to a
        // failed state in place so the user sees what went wrong instead of
        // the tile silently disappearing.
        set(s => ({
          jobs: s.jobs.map(j => j === newJob ? { ...j, id: j.id || `submit-fail-${Date.now()}`, status: 'failed', message: msg, error: msg } : j),
          isGenerating: s.jobs.some(j => j !== newJob && (j.status === 'running' || j.status === 'queued')),
        }))
        console.error('Edit generation failed:', msg)
      }
      return  // Don't fall through to normal generation
    }

    const isViggleRemakeModel = remakeEditSubMode(selectedModelType) !== null
    const remakeError = studioRemakeInputError(state)
    if (remakeError) {
      set({ promptEnhanceError: remakeError })
      return
    }

    const params: Record<string, unknown> = { ...state.params, generation_mode: state.generationMode, workspace: state.activeWorkspace }
    delete params.source_audio_transcript_in_prompt
    delete params.source_audio_transcript_for_enhancement
    Object.assign(params, _sourceAudioTranscriptRequestParams(state))
    if (isViggleRemakeModel) {
      params.video_guide = state.editVideoPath
      params.image_refs = [...(state.params.image_refs || [])]
      if (selectedModelType === ALIGNED_REMAKE_SWAP_MODEL) {
        delete params.viggle_remake_frame_times
        params.video_prompt_type = 'IVU2'
        params.audio_prompt_type = 'K'
      } else {
        params.viggle_remake_frame_times = [...(state.params.viggle_remake_frame_times || [])]
      }
      params.viggle_trim_start = state.params.viggle_trim_start ?? 0
      params.viggle_trim_end = state.params.viggle_trim_end ?? (345 / 24)
      params.image_mode = 0
    } else {
      delete params.viggle_remake_frame_times
      delete params.viggle_trim_start
      delete params.viggle_trim_end
    }
    // Generate and Add to Queue consume the text/plan already visible in Studio.
    // Older saved Auto/Creative settings must not schedule an unseen LLM pass.
    delete params._deferred_prompt_enhance
    delete params._enhance_on_generation
    if (deferredEnhance) params._enhance_on_generation = true
    if (state.generationMode === 'video') {
      const reviewedH3Plan = !deferredEnhance && state.h3WindowPlan && (
        isOmniReference ? state.h3WindowPlan.plan_kind === 'reference_sequence'
          : state.h3WindowPlan.plan_kind !== 'reference_sequence'
      ) ? state.h3WindowPlan : null
      params.minimax_h3_sequence_prompt_mode = deferredEnhance ? 'adaptive' : reviewedH3Plan
        ? (reviewedH3Plan.planning_style === 'adaptive' ? 'adaptive' : reviewedH3Plan.planning_style === 'creative' ? 'creative' : 'auto') : 'manual'
      params.minimax_h3_window_storyboard = deferredEnhance || !!reviewedH3Plan
      params.ltx_window_prompt_mode = deferredEnhance ? 'auto' : 'manual'
    }
    if (state.generationMode === 'video') {
      params._studio_video_workflow = state.studioVideoWorkflow
    }
    const useStudioFrameInputs = state.studioVideoWorkflow !== 'animate'
      && (!primaryStudioCreate || activeCreateRoute === 'guided' || activeCreateRoute === 'avatar')
    if (primaryStudioCreate && activeCreateRoute === 'generate') {
      // Generate is deliberately text-only. Preserve any hidden Guided inputs
      // in Studio state so switching back restores them, but never let those
      // paths or their letter flags leak into this submission.
      params.image_prompt_type = ''
      delete params.image_start
      delete params.image_end
      delete params.image_refs
      delete params.frames_positions
      const videoPromptType = String(params.video_prompt_type || '').replace(/KFI/g, '')
      if (videoPromptType) params.video_prompt_type = videoPromptType
      else delete params.video_prompt_type
    }
    // This is an ephemeral submit contract, never durable Studio state. It is
    // set again below only when the exact visible H3 window plan is included
    // in this submission.
    delete params._h3_window_plan_reviewed
    let effectiveH3SequenceClipFrames: number | null = null
    let h3ManualSequencePrompts: string[] | null = null
    let h3ManualFirstLastPrompts: string[] | null = null
    let continuationSourceContextFrames = 0

    if (
      state.generationMode === 'video'
      && state.modelOptions?.infer_audio_prompt_from_guide === true
      && params.audio_guide
      && (!params.video_guide || !String(params.video_prompt_type || '').includes('V'))
    ) {
      const audioPromptType = String(params.audio_prompt_type || '')
      if (![...'AK2'].some(letter => audioPromptType.includes(letter))) {
        // The visible soundtrack tile and its hidden mode must travel as one
        // contract. This also heals Load Settings from an affected sidecar.
        params.audio_prompt_type = `A${audioPromptType}`
      }
    }

    // H3 video-to-audio freezes the Control Video's pictures, so any
    // remembered V2V mask/edit controls are irrelevant. Normalize the request
    // copy here as a durable safety net for loaded sidecars and older saved UI
    // state; the user's friendly mode selection remains available in Studio.
    if (
      state.modelOptions?.video_to_video_inpaint === true
      && String(params.audio_prompt_type || '').includes('2')
    ) {
      params.video_prompt_type = 'GV'
      delete params.video_mask
      params.denoising_strength = 1.0
      params.masking_strength = 1.0
    }

    if (state.generationMode === 'video') {
      if (isPikaFlex) {
        params.minimax_h3_extended_duration = false
        if (isOmniReference) params.minimax_h3_multi_window = false
        else params.minimax_h3_reference_sequence = false
        if (!pikaSinglePassBackend && isOmniReference) params.minimax_h3_sequence_continuity = true
      }
      const fps = state.modelOptions?.fps ?? 16
      const supportsSlidingWindows = state.modelOptions?.sliding_window === true
      const minimumFrames = state.modelOptions?.frames_minimum ?? 1
      const maximumFrames = h3MaximumFrames(state.modelOptions, params.minimax_h3_extended_duration)
      const h3ReferenceSequenceRequested = (
        !pikaSinglePassBackend
        &&
        isOmniReference
        && params.minimax_h3_reference_sequence === true
      )
      const h3FirstLastMultiWindowRequested = (
        !pikaSinglePassBackend
        &&
        isH3Model
        && !isOmniReference
        && params.minimax_h3_multi_window === true
      )
      const ltxMultiWindowRequested = (
        isLtxSequenceModel
        && params.ltx_multi_window === true
      )
      const h3DirectOmniPass = (
        isOmniReference
        && !h3ReferenceSequenceRequested
      )
      const isVideoExtend = (
        state.studioVideoWorkflow === 'extend'
        && !isOmniReference
        && supportsSlidingWindows
      )
      continuationSourceContextFrames = isVideoExtend
        ? Math.max(0, state.slidingWindowOverlap - 1)
        : 0
      const requestedMinimumFrames = Math.max(
        1,
        minimumFrames - continuationSourceContextFrames,
      )
      const selectedWindowFrames = Math.max(
        minimumFrames,
        Math.round(state.slidingWindowSeconds * fps),
      )
      const selectedFirstWindowFrames = Math.max(
        requestedMinimumFrames,
        selectedWindowFrames - continuationSourceContextFrames,
      )
      effectiveH3SequenceClipFrames = maximumFrames
      if (h3ReferenceSequenceRequested && maximumFrames != null) {
        const sequenceBudget = effectiveH3OmniSequenceFrames({
          policy: state.modelOptions?.omni_sequence_memory_policy,
          resolution: String(params.resolution || ''),
          totalVramGb: state.systemStats?.gpu.vram_total_gb ?? 0,
          totalRamGb: state.systemStats?.ram?.total_gb ?? 0,
          minimumFrames,
          maximumFrames,
          frameStep: state.modelOptions?.frames_steps ?? 17,
          selectedFrames: Math.round(state.slidingWindowSeconds * fps),
          manualOverride: state.slidingWindowLocked,
        })
        effectiveH3SequenceClipFrames = sequenceBudget.frames
        params.minimax_h3_sequence_clip_frames = effectiveH3SequenceClipFrames
        params.minimax_h3_sequence_memory_override = state.slidingWindowLocked
      } else {
        delete params.minimax_h3_sequence_clip_frames
        delete params.minimax_h3_sequence_memory_override
      }
      let requestedFrames = Math.max(
        requestedMinimumFrames,
        Math.round(state.durationSeconds * fps),
      )
      const preserveRollingFramesTimeline = isH3RollingFramesTimeline({
        framesWorkflow: state.studioVideoWorkflow === 'frames',
        multiWindowRequested: h3FirstLastMultiWindowRequested,
        omniReference: isOmniReference,
        requestedFrames,
        continuationContextFrames: continuationSourceContextFrames,
        selectedWindowFrames: supportsSlidingWindows
          ? normalizeSlidingWindowFrames(selectedWindowFrames, {
              ...state.modelOptions?.sliding_window_defaults,
              window_max: params.minimax_h3_extended_duration === true
                && supportsH3ExtendedDuration(state.modelOptions)
                ? maximumFrames ?? state.modelOptions?.sliding_window_defaults?.window_max
                : state.modelOptions?.sliding_window_defaults?.window_max,
            })
          : selectedWindowFrames,
      })
      if (isPikaFlex && !h3ReferenceSequenceRequested && !h3FirstLastMultiWindowRequested
        && !isVideoExtend && maximumFrames != null) {
        requestedFrames = normalizeH3ClipFrames(
          Math.round(state.durationSeconds * fps),
          minimumFrames,
          maximumFrames,
          state.modelOptions?.frames_steps ?? 17,
        )
      } else if (h3DirectOmniPass && maximumFrames != null) {
        // Ordinary Omni generation is one native pass. Duration is the
        // user's requested pass length; Window Length is only the VRAM-aware
        // default. Never silently shorten a visible Duration merely because
        // the saved/automatic window state is smaller.
        requestedFrames = Math.min(maximumFrames, requestedFrames)
      } else if (
        isH3Model
        && !isOmniReference
        && !h3FirstLastMultiWindowRequested
      ) {
        requestedFrames = Math.min(
          requestedFrames,
          selectedFirstWindowFrames,
        )
      } else if (isLtxSequenceModel && !ltxMultiWindowRequested) {
        requestedFrames = Math.min(
          requestedFrames,
          selectedFirstWindowFrames,
        )
      } else if (!supportsSlidingWindows && maximumFrames != null) {
        requestedFrames = Math.min(maximumFrames, requestedFrames)
      } else if (
        supportsSlidingWindows
        && maximumFrames != null
        && requestedFrames + continuationSourceContextFrames <= maximumFrames + 1
        && !preserveRollingFramesTimeline
      ) {
        requestedFrames = Math.min(
          maximumFrames - continuationSourceContextFrames,
          requestedFrames,
        )
      }
      if (!pikaSinglePassBackend && isH3Model && maximumFrames != null) {
        // A rolling Frames storyboard can end on a partial continuation span;
        // snapping its total timeline onto the native clip lattice creates an
        // extra window (for example 336 becomes 345 at 24 fps). Single-pass,
        // References, and continuation jobs keep their existing native repair.
        requestedFrames = normalizeH3TimelineFramesForSubmission({
          requestedFrames,
          minimumFrames,
          maximumFrames,
          frameStep: state.modelOptions?.frames_steps ?? 17,
          continuationContextFrames: continuationSourceContextFrames,
          preserveRollingFramesTimeline: preserveRollingFramesTimeline || (
            isPikaFlex && h3ReferenceSequenceRequested
            && effectiveH3SequenceClipFrames != null && requestedFrames > effectiveH3SequenceClipFrames
          ),
        })
      }
      params.video_length = requestedFrames
      if (h3ReferenceSequenceRequested && effectiveH3SequenceClipFrames != null
        && requestedFrames <= effectiveH3SequenceClipFrames) {
        // A single pass accepts paragraphs as written, even if a loaded
        // recipe still has sequence mode enabled.
        params.minimax_h3_reference_sequence = false
      }

      if (isPikaFlex && !h3ReferenceSequenceRequested && !h3FirstLastMultiWindowRequested && !isVideoExtend) {
        // An explicit native Pika pass keeps its full requested duration. Keep the old window/memory fields
        // harmlessly synchronized so restored Auto state cannot shorten it.
        params.sliding_window_size = requestedFrames
        params.sliding_window_overlap = 0
        params.sliding_window_discard_last_frames = 0
        clearPikaFlexSequenceFields(params)
      } else if (supportsSlidingWindows) {
        const swDefaults = state.modelOptions?.sliding_window_defaults
        let windowFrames = h3DirectOmniPass
          ? requestedFrames
          : Math.round(state.slidingWindowSeconds * fps)
        if (swDefaults) {
          const windowMaximum = params.minimax_h3_extended_duration && supportsH3ExtendedDuration(state.modelOptions)
            ? maximumFrames ?? windowFrames : swDefaults.window_max ?? windowFrames
          windowFrames = normalizeSlidingWindowFrames(windowFrames, {
            ...swDefaults,
            window_max: windowMaximum,
          })
        }
        params.sliding_window_size = windowFrames
        params.sliding_window_overlap = _normalizeSlidingWindowOverlap(
          state.slidingWindowOverlap,
          swDefaults,
        )
        const h3FramesStoryboardRequested = (
          state.studioVideoWorkflow === 'frames'
          && h3FirstLastMultiWindowRequested
          && !isOmniReference
        )
        params.sliding_window_discard_last_frames = h3FramesStoryboardRequested
          ? resolveH3StoryboardDiscardFrames(swDefaults, params.custom_settings)
          : swDefaults?.discard_last_frames ?? 0
        if (isH3Model) {
          const nativeRecommendation = h3DirectOmniPass
            ? recommendedH3PassProfile(
                state.modelOptions?.omni_sequence_memory_policy,
                String(params.resolution || ''),
                state.systemStats?.gpu.vram_total_gb ?? 0,
                state.systemStats?.ram?.total_gb ?? 0,
              )
            : null
          const directOmniDurationOverride = h3DirectOmniPass && (
            state.slidingWindowLocked
            || nativeRecommendation?.supported === false
            || (
              nativeRecommendation?.frames != null
              && requestedFrames > nativeRecommendation.frames
            )
          )
          // Raising the visible one-pass Omni Duration above Auto's
          // recommendation is itself an intentional override. Derive this
          // again at submit time so model switches, loaded sidecars, or a
          // cached UI state cannot lose the user's selection.
          params.sliding_window_memory_override = (
            state.slidingWindowLocked || directOmniDurationOverride
          )
        } else if (state.modelOptions?.sliding_window_memory_policy?.manual_override) {
          params.sliding_window_memory_override = state.slidingWindowLocked
        } else {
          delete params.sliding_window_memory_override
        }
      } else {
        delete params.sliding_window_size
        delete params.sliding_window_overlap
        delete params.sliding_window_discard_last_frames
        delete params.sliding_window_memory_override
      }

      if (
        h3FirstLastMultiWindowRequested
        && params.minimax_h3_window_storyboard === false
        && requestedFrames + continuationSourceContextFrames > Number(params.sliding_window_size || 0)
      ) {
        h3ManualFirstLastPrompts = String(params.prompt || '')
          .replace(/\r\n?/g, '\n')
          .split('\n')
          .map(line => line.trim())
          .filter(Boolean)
        const expectedPromptCount = h3SlidingWindowCount({
          totalFrames: requestedFrames + continuationSourceContextFrames,
          windowFrames: Number(params.sliding_window_size || requestedFrames),
          overlapFrames: Number(params.sliding_window_overlap || 0),
          discardFrames: Number(params.sliding_window_discard_last_frames || 0),
        })
        if (h3ManualFirstLastPrompts.length !== expectedPromptCount) {
          set({
            promptEnhanceError: `This First / Last sequence needs ${expectedPromptCount} prompt lines, one per window; found ${h3ManualFirstLastPrompts.length}. Adjust the prompt lines or press Enhance to plan the sequence before generating.`,
          })
          return
        }
        params.h3_window_prompts = h3ManualFirstLastPrompts
      }

      if (
        ltxMultiWindowRequested
        && params.ltx_window_prompt_mode === 'manual'
        && requestedFrames + continuationSourceContextFrames > Number(params.sliding_window_size || 0)
      ) {
        const ltxManualPrompts = String(params.prompt || '')
          .replace(/\r\n?/g, '\n')
          .split('\n')
          .map(line => line.trim())
          .filter(Boolean)
        const expectedPromptCount = h3SlidingWindowCount({
          totalFrames: requestedFrames,
          windowFrames: Number(params.sliding_window_size || requestedFrames),
          overlapFrames: Number(params.sliding_window_overlap || 0),
          discardFrames: Number(params.sliding_window_discard_last_frames || 0),
        })
        if (ltxManualPrompts.length !== expectedPromptCount) {
          set({
            promptEnhanceError: `This LTX sequence needs ${expectedPromptCount} prompt lines, one per window; found ${ltxManualPrompts.length}. Adjust the prompt lines or press Enhance to plan the sequence before generating.`,
          })
          return
        }
        params.ltx_window_prompts = ltxManualPrompts
      }

      if (
        params.minimax_h3_reference_sequence === true
        && params.minimax_h3_sequence_prompt_mode === 'manual'
        && effectiveH3SequenceClipFrames != null
      ) {
        h3ManualSequencePrompts = String(params.prompt || '')
          .replace(/\r\n?/g, '\n')
          .split('\n')
          .map(line => line.trim())
          .filter(Boolean)
        const nativeContinuation = params.minimax_h3_sequence_continuity !== false
        const expectedPromptCount = h3OmniSequenceWindowCount({
          totalFrames: requestedFrames,
          windowFrames: effectiveH3SequenceClipFrames,
          overlapFrames: Number(params.sliding_window_overlap || 0),
          nativeContinuation,
        })
        if (h3ManualSequencePrompts.length !== expectedPromptCount) {
          const unit = nativeContinuation ? 'window' : 'clip'
          set({
            promptEnhanceError: `This Reference sequence needs ${expectedPromptCount} prompt lines, one per ${unit}; found ${h3ManualSequencePrompts.length}. Adjust the prompt lines or press Enhance to plan the sequence before generating.`,
          })
          return
        }
        params.h3_window_prompts = h3ManualSequencePrompts
      }
    }

    if (isOmniReference) {
      // Ref2VA has its own ordered media manifest. Do not let a saved Frames,
      // Multi-Shot, Extend, or Blend state silently enter those pipelines.
      params.image_mode = 0
      params.image_prompt_type = ''
      delete params.image_start
      delete params.image_end
      delete params.image_refs
      delete params.frames_positions
      delete params.video_source
      // The References manifest owns typed voice/style/sound/drive audio.
      // Clear a Frames soundtrack before it can be mistaken for a References
      // source. Preserve only the explicit legacy API contract (AD + source).
      const hasLegacyExactDrive = String(params.audio_prompt_type || '').trim() === 'AD'
        && Boolean(params.audio_guide || (params as Record<string, unknown>).input_waveform)
      if (!hasLegacyExactDrive) {
        delete params.audio_guide
        delete (params as Record<string, unknown>).input_waveform
        delete params.audio_frame_offset
        params.audio_prompt_type = ''
      }
      const videoPromptType = String(params.video_prompt_type || '').replace(/KFI/g, '')
      if (videoPromptType) params.video_prompt_type = videoPromptType
      else delete params.video_prompt_type
    } else {
      // Keep Omni references in the model's in-memory working set, but do not
      // leak them into unrelated model requests or their saved sidecars.
      delete params.minimax_h3_references
      delete params.minimax_h3_reference_detail
      delete params.minimax_h3_reference_sequence
      delete params.minimax_h3_sequence_continuity
      delete params.minimax_h3_sequence_clip_frames
      delete params.minimax_h3_sequence_memory_override
    }
    if (!isH3Model) {
      delete params.minimax_h3_multi_window
      delete params.minimax_h3_sequence_prompt_mode
    }
    if (!isLtxSequenceModel) {
      delete params.ltx_multi_window
      delete params.ltx_window_prompt_mode
      delete params.ltx_window_prompts
      delete params._ltx_original_prompt
    }
    if (!state.modelOptions?.minimax_h3_text_encoder_choices?.length) {
      delete params.minimax_h3_text_encoder
    }
    if (state.modelOptions?.minimax_h3_video_vae_choices?.length) {
      if (!state.modelOptions.minimax_h3_video_vae_choices.some(choice => choice.value === params.minimax_h3_video_vae)) params.minimax_h3_video_vae = 'auto'
    } else delete params.minimax_h3_video_vae
    if (state.modelOptions?.ltx25_video_vae_choices?.length) {
      const validLtx25VideoVae = state.modelOptions.ltx25_video_vae_choices.some(
        choice => choice.value === params.ltx25_video_vae
      )
      if (!validLtx25VideoVae) {
        params.ltx25_video_vae = (
          state.modelOptions.ltx25_video_vae_default
          || state.modelOptions.ltx25_video_vae_choices[0].value
        )
      }
    } else {
      delete params.ltx25_video_vae
    }
    if (state.modelOptions?.sla_attention || state.modelOptions?.sol_attention || state.modelOptions?.veda_attention) {
      params.override_attention = normalizeH3Attention(state.modelOptions, params.override_attention)
    } else {
      delete params.override_attention
    }
    if (isPikaFlexModelType(params.model_type, state.modelOptions)) {
      // Resolve capability from the selected Pika model while model options
      // may still belong to the checkpoint switched away from.
      clearPikaFlexCacheSettings(params.model_type, params, state.modelOptions)
    } else if (state.modelOptions?.first_block_cache) {
      const allowedThresholds = (
        state.modelOptions.skip_steps_multiplier_choices || []
      ).map(choice => choice[1])
      const requestedThreshold = Number(
        params.skip_steps_multiplier
        ?? state.modelOptions.default_skip_steps_multiplier
        ?? 0.08
      )
      params.skip_steps_multiplier = allowedThresholds.includes(requestedThreshold)
        ? requestedThreshold
        : (allowedThresholds[0] ?? 0.08)
      params.skip_steps_start_step_perc = Math.max(
        0,
        Math.min(
          100,
          Number(
            params.skip_steps_start_step_perc
            ?? state.modelOptions.default_skip_steps_start_step_perc
            ?? 25
          ),
        ),
      )
      if (params.skip_steps_cache_type !== 'first_block') {
        params.skip_steps_cache_type = ''
      }
    } else {
      delete params.skip_steps_cache_type
      delete params.skip_steps_multiplier
      delete params.skip_steps_start_step_perc
    }

    // STG (Spatio-Temporal Guidance) wiring. The backend only runs STG when
    // perturbation_switch === 2 (skip-self-attention) — stg_scale alone is
    // inert. Derive the switch from the slider so an untouched slider keeps
    // the exact request shape from before this feature existed, and strip
    // all perturbation params for models without the capability so a stale
    // value can't leak across a model switch.
    if (state.modelOptions?.perturbation) {
      const stg = params.stg_scale as number | undefined
      if (stg !== undefined) {
        params.perturbation_switch = stg > 0 ? 2 : 0
      }
    } else {
      delete params.stg_scale
      delete params.perturbation_switch
      delete params.perturbation_layers
      delete params.perturbation_start_perc
      delete params.perturbation_end_perc
    }
    // Reference pipeline is a per-model capability — strip a stale toggle
    // value if the user switched to a model that doesn't support it.
    if (!(state.modelOptions as Record<string, unknown> | null)?.reference_pipeline) {
      delete params.reference_pipeline
    }

    // Tag avatar/edit-mode generations with their sub-mode so the gallery's
    // Edits filter and the loadSettingsFromOutput restore path can identify
    // them. Dedicated edit endpoints tag their jobs on the server; this is
    // retained for compatible generic edit submissions.
    if (state.generationMode === 'avatar' && state.editSubMode) {
      params.edit_sub_mode = state.editSubMode
    }

    // Default I2V / video-source strength. Distilled LTX-2 pipelines produce
    // noticeably better motion when the input anchor is at 0.7 instead of
    // tight-locked 1.0 — matches ComfyUI's reference distilled workflows
    // (stage 1 / single-stage both use 0.7). Dev and other families keep 1.0.
    // User can override via the slider; this only fires when the param isn't
    // already set.
    const _defaultIVS = (() => {
      const mt = (params.model_type as string) || ''
      return mt.includes('distilled') ? 0.7 : 1.0
    })()

    // force_fps="control" models (SCAIL-2 class) generate at the control
    // video's frame rate, but durationSeconds→video_length math uses the
    // model's nominal fps (16). Against a 25fps guide that under-counts
    // frames by a third: a "10s" request would cover only 6.4s of the
    // source performance. When the guide's real fps is known (probed at
    // upload), recompute the frame count at the rate the output will
    // actually play at.
    if (
      state.generationMode === 'video' &&
      params.video_guide &&
      params.force_fps === 'control' &&
      state.guideVideoFps && state.guideVideoFps > 0
    ) {
      // Cap at 30fps to match the server's follow-rate cap — a 60fps
      // guide would double the frame count (and sliding windows) for
      // no visible gain.
      const fpsUsed = Math.min(state.guideVideoFps, 30)
      params.video_length = Math.max(5, Math.round(state.durationSeconds * fpsUsed))
    }
    // Always tell the server what duration the user actually asked for.
    // For control-fps models the server recomputes video_length from
    // this at the guide's REAL frame rate — the durable fix for stale
    // restores (Load Settings from old sidecars carries frame counts
    // computed under the wrong fps) and for sessions where the guide's
    // fps never got probed. Underscore keys ride through harmlessly.
    if (state.generationMode === 'video' && params.video_guide) {
      ;(params as Record<string, unknown>)._duration_seconds = state.durationSeconds
    }

    // Smart multi-line prompt handling for video Frames mode:
    // When there's no sliding window (single window), send all lines as ONE prompt
    // with newlines preserved (LTX uses newlines as temporal markers within the clip).
    // When there IS sliding window, each line becomes a window prompt (mode 1).
    if (state.generationMode === 'video' && (isOmniReference || state.params.image_mode !== 2)) {
      const prompt = (params.prompt as string) || ''
      const h3WindowPromptRoutingEnabled = !isH3Model || (
        isOmniReference
          ? params.minimax_h3_reference_sequence === true
          : params.minimax_h3_multi_window === true
      )
      const ltxWindowPromptRoutingEnabled = (
        !isLtxSequenceModel
        || params.ltx_multi_window === true
      )
      const hasSlidingWindow = state.modelOptions?.sliding_window === true
        && h3WindowPromptRoutingEnabled
        && ltxWindowPromptRoutingEnabled
        && Number(params.video_length || 0) + continuationSourceContextFrames
          > Number(params.sliding_window_size || 0)
      if (
        hasSlidingWindow
        && (
          state.modelOptions?.sliding_window_auto_prompt_pacing === true
          || (
            isLtxSequenceModel
            && params.ltx_window_prompt_mode !== 'manual'
          )
        )
      ) {
        // Auto planners receive one complete story idea. The backend then
        // compiles exact H3 Context-IR or LTX prose for each native pass.
        params.multi_prompts_gen_type = 2
      } else if (hasSlidingWindow && prompt.includes('\n')) {
        // Sliding window: each line = one window prompt (rolling generation)
        params.multi_prompts_gen_type = 1
      } else if (!hasSlidingWindow && prompt.includes('\n')) {
        // No sliding window — send entire prompt as one (multi_prompts_gen_type=2 preserves newlines)
        params.multi_prompts_gen_type = 2
      }
    }

    // Paragraphs in the image composer describe one still, not separate
    // sliding-window prompts. Otherwise a pasted "Image prompt:" heading
    // becomes the entire first (and only) image request.
    if (state.generationMode === 'image') params.multi_prompts_gen_type = 2

    // Post-processing settings
    if (state.generationMode !== 'video' && state.generationMode !== 'avatar') delete params.face_refiner
    if (state.generationMode !== 'video') params.temporal_upsampling = ''
    const effectiveUpsamplingImageMode = state.generationMode === 'image'
      ? 1
      : state.generationMode === 'video' || state.generationMode === 'avatar'
        ? Number(params.image_mode ?? 0)
        : -1
    const activeUpsamplingModelOptions = modelOptionsForSelectedModel(
      state.modelOptions,
      String(params.model_type || ''),
    )
    params.spatial_upsampling = state.generationMode === 'audio'
      ? ''
      : sanitizeH3VaeUpsampling(
          state.spatialUpsampling,
          activeUpsamplingModelOptions,
          effectiveUpsamplingImageMode,
        )
    if (state.filmGrainIntensity > 0) {
      params.film_grain_intensity = state.filmGrainIntensity
      params.film_grain_saturation = state.filmGrainSaturation
    }
    // Voice clone (SeedVC) — only send if the user explicitly enabled
    // it AND provided at least one reference. Backend defaults all three
    // params to falsy if absent (postprocessing step is a no-op).
    if (state.voiceCloneEnabled && state.voiceCloneRefs.length > 0) {
      const validRefs = state.voiceCloneRefs.filter(r => r && r.path)
      if (validRefs.length > 0) {
        params.voice_clone_enabled = true
        params.voice_clone_mode = state.voiceCloneMode
        // Pass server-side paths (already uploaded via /api/v1/upload-audio).
        params.voice_clone_refs = validRefs.map(r => r.path)
      }
    }

    // Image mode: force single frame + image output format
    // Backend uses image_mode > 0 to determine output as image (.jpg) vs video (.mp4)
    if (state.generationMode === 'image') {
      params.video_length = 1
      const workflow = state.studioImageWorkflow === 'upscale'
        ? 'generate'
        : state.studioImageWorkflow
      params._studio_image_workflow = workflow
      params.image_mode = workflow === 'inpaint' || workflow === 'outpaint' ? 2 : 1

      if (workflow === 'inpaint' || workflow === 'outpaint') {
        params.image_guide = state.imageWorkflowSourcePath
        params.image_mask = workflow === 'inpaint'
          ? state.imageWorkflowMaskPath
          : undefined
        params.video_prompt_type = state.modelOptions?.inpaint_video_prompt_type || 'VAG'
        if (state.modelOptions?.image_ref_inpaint && state.imageRefs.length > 0) {
          params.video_prompt_type += 'I'
        }
        params.video_guide_outpainting = workflow === 'outpaint'
          ? [
              state.imageOutpaintPadding.top,
              state.imageOutpaintPadding.bottom,
              state.imageOutpaintPadding.left,
              state.imageOutpaintPadding.right,
            ].join(' ')
          : ''
        if (!state.modelOptions?.image_ref_inpaint) delete params.image_refs
        params.remove_background_images_ref = 0
      } else {
        if (!String(params.video_prompt_type || '').includes('V')) delete params.image_guide
        delete params.image_mask
        delete params.video_guide_outpainting
        if (workflow === 'generate' && state.imageRefs.length === 0) {
          delete params.image_refs
          params.remove_background_images_ref = 0
          // Control-image transfer can be used without reference images.
          params.video_prompt_type = String(params.video_prompt_type || '').replace(/[KI]/g, '')
        }
      }
    }

    // Writing preferences belong only to speech outputs and writer requests.
    if (state.generationMode !== 'audio' || state.audioSubMode !== 'speech') {
      delete params._speech_writer_instructions
      delete params._speech_writer_target_minutes
    }
    // Audio mode: branch by sub-mode (Speech/Music vs SFX)
    if (state.generationMode === 'audio') {
      // Record the active sub-tab in the request so it lands in the
      // .meta.json sidecar — Load Settings uses it to restore Speech /
      // Music / SFX, not just the Audio tab. Underscore keys ride
      // through generation untouched, same as _tts_*. Music also saves
      // its song-writer inputs (UI-only, not consumed by generation).
      params._audio_sub_mode = state.audioSubMode
      if (state.audioSubMode === 'music') {
        params._music_description = state.musicDescription || ''
        params._music_instrumental = !!state.musicInstrumental
        if (params.model_type === 'yue2' || state.modelOptions?.yue2_composition) {
          const musicSettings = {...(params.custom_settings as Record<string, unknown> | undefined), instrumental: !!state.musicInstrumental}
          params.custom_settings = musicSettings
          if (state.musicInstrumental) {
            params.model_mode = 0
            params.custom_settings = {...musicSettings, abc: ''}
            params.audio_prompt_type = ''
            delete params.audio_guide
          }
        }
      }
      if (state.audioSubMode === 'sfx') {
        // SFX mode: use MMAudio to generate sound effects
        // MMAudio runs as post-processing on a video model, so use a video model as carrier
        const sfxModel = params.model_type as string
        const isSfxVirtual = sfxModel.startsWith('mmaudio_')
        if (isSfxVirtual) {
          // Swap virtual MMAudio model for a real video model; backend uses MMAudio params
          params.model_type = 'ltx2_22B_distilled_1_1'
          // Keep the virtual id so Load Settings can restore the SFX tab's
          // model selection (the sidecar otherwise records only the carrier).
          params._sfx_virtual_model = sfxModel
        }
        params.MMAudio_setting = 1
        // Always set MMAudio variant explicitly so backend doesn't fall back to server config
        params._mmaudio_variant = sfxModel === 'mmaudio_nsfw' ? 'nsfw' : 'v2'
        // Copy MMAudio prompt into main prompt field (for API validation & metadata)
        if (!params.prompt && params.MMAudio_prompt) {
          params.prompt = params.MMAudio_prompt
        }
        params.sfx_mode = true
        params.duration_seconds = state.durationSeconds
        // Generate a minimal video if no video_guide uploaded (1 frame), then run MMAudio
        if (!params.video_guide) {
          params.video_length = 17  // Minimum viable video for MMAudio (~1s)
          params.num_inference_steps = 4
        } else {
          params.video_length = 0  // No video gen needed — just run MMAudio on uploaded video
        }
        params.image_mode = 0
        // Clear video-specific params
        delete params.sliding_window_size
        delete params.sliding_window_overlap
        delete params.sliding_window_discard_last_frames
      } else {
        // Speech/Music TTS mode
        params.video_length = 0
        params.image_mode = 0
        params.multi_prompts_gen_type = 2  // Preserve full text as one prompt (don't split by newlines)
        if (state.audioSubMode === 'speech') {
          applyTtsVoices(params, state.ttsVoices, state.ttsVoiceCount, state.modelOptions)
        }
        // TTS duration (max duration for the model to generate)
        if (state.modelOptions?.audio_only) {
          // Prefer the slider's `default` (some TTS models — e.g. DramaBox —
          // set default=0 to mean "auto-derive duration from prompt"); fall
          // back to `max` then 600.
          const ds = state.modelOptions.duration_slider
          const sliderDefault = ds?.default ?? ds?.max ?? 600
          params.duration_seconds = ds && state.modelOptions.speech_auto_duration
            ? state.durationSeconds === 0 && state.modelOptions.speech_auto_duration
              ? 0 : Math.max(1, Math.min(ds.max, state.durationSeconds))
            : ds && (state.modelOptions.audio_segment_max_seconds || ds.max <= 15
              || isFishSpeechArchitecture(state.modelOptions.architecture))
            ? Math.max(ds.min, Math.min(ds.max, state.durationSeconds))
            : state.durationSeconds < 30 ? sliderDefault : state.durationSeconds
        }
        // Let the TTS model use its own defaults for steps/guidance if ours are video defaults
        if ((params.num_inference_steps as number) > 0 && state.modelOptions?.default_num_inference_steps == null) {
          params.num_inference_steps = 0
        }
        // Clear video-specific params
        delete params.sliding_window_size
        delete params.sliding_window_overlap
        delete params.sliding_window_discard_last_frames
      }
    }

    // Defensive cleanup: strip stale "V" (Source Video / extend) flag from
    // image_prompt_type when we're NOT entering the extend/continue path.
    //
    // The leak: when the user does a video extend (image_mode=3 +
    // continueVideoPath) and submits, the continue-mode branch below sets
    // params.image_prompt_type = "V". That mutation is on the local params
    // copy and shouldn't persist, BUT load-settings (loadSettingsFromOutput
    // at line 5284) DOES restore image_prompt_type from sidecar metadata
    // into state.params.image_prompt_type. So after extending a video and
    // then switching back to Frames mode via ModeToggle (which only flips
    // image_mode 3 -> 0, leaving image_prompt_type untouched), the next
    // generation carries forward image_prompt_type="V" from state.
    //
    // The single-clip and end-image handlers below only APPEND flags
    // (e.g. "S" + "V" -> "SV"), they never strip stale ones. So the "V"
    // survives, the backend (wgp.py:941-943) sees it and demands
    // video_source — but the user is in Frames mode with no source video.
    //
    // Symptom user reported: "I did a video extend and it worked. then I
    // switched to normal video mode and it keeps telling me to load a
    // source video. even after I refresh the page and try a new generation."
    //
    // Fix: strip "V" up-front unless we're going to re-add it in the
    // continue/extend branch below. The continue branch (image_mode === 3
    // + continueVideoPath) re-sets image_prompt_type = "V" wholesale, so
    // stripping here is safe — that branch puts it back.
    const willEnterContinueBranch = state.generationMode === 'video'
      && (params.image_mode === 3 || state.params.image_mode === 3)
      && !!state.continueVideoPath
    if (!willEnterContinueBranch) {
      const ipt = (params.image_prompt_type as string) || ''
      if (ipt.includes('V')) {
        params.image_prompt_type = ipt.replace(/V/g, '')
      }
      // Same stale-flag defense for the "T" temporal-alignment flag the
      // continue branch adds to video_prompt_type (see below). Without a
      // source video it's a backend no-op (alignment shift = 0 frames),
      // but stripping keeps restored-from-sidecar state from carrying it
      // into unrelated generations. Only the TRAILING "T" is that flag — an
      // internal "T" is the depth_temporal control letter (PTVG/TVG/TEVG),
      // and a global strip turned "Motion + Temporal Depth" (PTVG) into plain
      // "Transfer Human Motion" (PVG) at submit time, so use /T$/.
      const vptClean = (params.video_prompt_type as string) || ''
      if (vptClean.endsWith('T')) {
        params.video_prompt_type = vptClean.replace(/T$/, '')
      }
    }

    // Multi-clip path
    if (
      state.generationMode === 'video'
      && !isOmniReference
      && state.params.image_mode === 2
    ) {
      const clips = state.clips
      const imagePaths: string[] = []
      const endImagePaths: string[] = []
      let hasAnyEndImage = false

      for (const clip of clips) {
        if (clip.startImage) {
          try {
            const result = await api.uploadImage(clip.startImage)
            imagePaths.push(result.path)
          } catch (e) {
            console.error('Failed to upload clip image:', e)
            imagePaths.push('')
          }
        } else if (clip.startImagePath) {
          imagePaths.push(clip.startImagePath)
        } else {
          imagePaths.push('')
        }

        // Upload end images (seamless mode)
        if (clip.endImage) {
          try {
            const result = await api.uploadImage(clip.endImage)
            endImagePaths.push(result.path)
            hasAnyEndImage = true
          } catch (e) {
            console.error('Failed to upload clip end image:', e)
            endImagePaths.push('')
          }
        } else if (clip.endImagePath) {
          endImagePaths.push(clip.endImagePath)
          hasAnyEndImage = true
        } else {
          endImagePaths.push('')
        }
      }

      let promptLines: string[]
      if (state.singlePromptMode) {
        const p: string = clips[0]?.prompt || (params.prompt as string) || ''
        promptLines = clips.map(() => p)
      } else {
        promptLines = clips.map(c => c.prompt || '')
      }

      params.prompt = promptLines.join('\n')
      params.image_start = imagePaths
      if (hasAnyEndImage) {
        params.image_end = endImagePaths
      }
      params.multi_prompts_gen_type = 3
      params.image_mode = 0
      params.image_prompt_type = hasAnyEndImage ? 'SE' : 'S'
      if (params.input_video_strength == null) params.input_video_strength = _defaultIVS
    }
    // Single I2V path: Upload images if present (new File upload takes priority)
    // Skip in image mode — startImage is for video I2V, not image generation
    else if (!isOmniReference && useStudioFrameInputs && state.startImage && state.generationMode !== 'image') {
      try {
        const result = await api.uploadImage(state.startImage)
        params.image_start = result.path
        params.image_mode = 0
        const ipt = (params.image_prompt_type as string) || ''
        if (!ipt.includes('S')) params.image_prompt_type = 'S' + ipt
        if (params.input_video_strength == null) params.input_video_strength = _defaultIVS
      } catch (e) {
        console.error('Failed to upload start image:', e)
        if (state.studioVideoWorkflow === 'avatar') {
          set({ promptEnhanceError: 'The Avatar anchor image could not be uploaded. Try selecting it again.' })
          return
        }
      }
    } else if (!isOmniReference && useStudioFrameInputs && params.image_start && state.generationMode !== 'image') {
      // Re-roll case: image_start is already an absolute path from sidecar metadata
      params.image_mode = 0
      const ipt = (params.image_prompt_type as string) || ''
      if (!ipt.includes('S')) params.image_prompt_type = 'S' + ipt
      if (params.input_video_strength == null) params.input_video_strength = _defaultIVS
    }
    if (!isOmniReference && useStudioFrameInputs && state.studioVideoWorkflow !== 'avatar' && state.endImage) {
      try {
        const result = await api.uploadImage(state.endImage)
        params.image_end = result.path
        const ipt = (params.image_prompt_type as string) || ''
        if (!ipt.includes('E')) params.image_prompt_type = ipt + 'E'
      } catch (e) {
        console.error('Failed to upload end image:', e)
      }
    } else if (!isOmniReference && useStudioFrameInputs && state.studioVideoWorkflow !== 'avatar' && params.image_end) {
      const ipt = (params.image_prompt_type as string) || ''
      if (!ipt.includes('E')) params.image_prompt_type = ipt + 'E'
    }

    // Continue mode: set video_source and image_prompt_type="V"
    if (!isOmniReference && state.generationMode === 'video' && params.image_mode === 3 && state.continueVideoPath) {
      params.video_source = state.continueVideoPath
      params.image_prompt_type = 'V'
      params.image_mode = 0
      if (params.input_video_strength == null) params.input_video_strength = _defaultIVS
      // Temporal alignment: the UI scopes EVERYTHING to the new content —
      // durationSeconds is the extend length, and ControlVideoSection's
      // injected-frame positions are computed against that timeline. The
      // backend, however, defaults to interpreting frames_positions (and
      // control video / control audio alignment) against the FULL timeline
      // including the source clip (wgp.py: reset_control_aligment = "T" in
      // video_prompt_type; alignment_shift = source frames only when "T").
      // Without "T", a frame injected at "end of the new 20s" of a 10s clip
      // lands at the 20s mark of the 30s output — 10s early; on longer
      // sources the position can fall entirely INSIDE the source span and
      // visibly never happen. "T" = upstream's "Aligned to the beginning of
      // the First Window of the new Video Sample", which matches the UI.
      // Append the alignment flag as a TRAILING "T". Guard on endsWith, not
      // includes: a control value with an internal "T" is depth_temporal
      // (PTVG/TVG/TEVG), and an includes() guard would skip the append for
      // those — silently dropping temporal alignment on an extend that uses a
      // Temporal-Depth control video. endsWith adds the flag while leaving the
      // process letter intact; the display/persist/submit strips remove only
      // this trailing "T" again.
      const vptExtend = (params.video_prompt_type as string) || ''
      if (!vptExtend.endsWith('T')) {
        params.video_prompt_type = vptExtend + 'T'
      }
      // Duration is the amount of NEW content requested by the user. The
      // backend adds the source-tail overlap only to the model's first pass;
      // it is conditioning context and must not be subtracted here. If that
      // context pushes the request beyond one safe H3 pass, native sliding
      // windows are the correct behavior and preserve the requested length.
    }

    // Safety net: Studio Video mode ALWAYS produces video. The sub-mode
    // branches above translate image_mode 2/3 (Multi-Shot/Extend) to 0 + other
    // flags, but a plain T2V gen (no start image) hits none of them — so a
    // stale non-zero image_mode (e.g. an I2V clip's settings loaded via the
    // pencil, or Extend mode left without a source video) would leak through
    // and the backend (is_image = image_mode > 0) would emit a single PNG
    // instead of a video. Force video output here, after the sub-mode branches
    // have already read image_mode.
    if (state.generationMode === 'video') {
      params.image_mode = 0
    }

    // Image references (from ImageRefSection)
    const imageReferenceWorkflowActive = (
      state.generationMode !== 'video'
      || useStudioFrameInputs
    ) && (
      state.generationMode !== 'image'
      || state.studioImageWorkflow === 'generate'
      || !!state.modelOptions?.image_ref_inpaint
    )
    const imageReferenceChoices = state.modelOptions?.image_ref_choices?.choices ?? []
    const isFlux3KleinImageGenerate = (
      String(params.model_type || '').startsWith('flux3_klein')
      && state.generationMode === 'image'
      && state.studioImageWorkflow === 'generate'
    )
    const isH3ImageGenerate = (
      params.model_type === 'h3_image'
      && state.generationMode === 'image'
      && state.studioImageWorkflow === 'generate'
    )
    const isIdeogram46Image = state.generationMode === 'image'
      && selectedModelDefinition?.supports_image_edit_workspace === true
    const isMossImageEditGenerate = (
      state.generationMode === 'image'
      && state.studioImageWorkflow === 'generate'
      && selectedModelDefinition?.architecture === 'moss_image'
      && selectedModelDefinition.supports_instruction_image_edit === true
    )
    // model_mode belongs to families that explicitly declare model_modes.
    // The generic params snapshot can retain it after a model switch (for
    // example from a music workflow); these native image pipelines use the
    // distinct `image_mode` selector, so omit the unrelated field on submit.
    const nativeOrderedImageReferences = isFlux3KleinImageGenerate || isMossImageEditGenerate || isH3ImageGenerate
      || (isIdeogram46Image && state.studioImageWorkflow === 'generate')
    if (
      (nativeOrderedImageReferences || isIdeogram46Image)
      && state.modelOptions != null
      && state.modelOptions.model_type === params.model_type
      && !state.modelOptions.model_modes
    ) {
      delete params.model_mode
    }
    const nativeImageModelLabel = isIdeogram46Image ? 'Ideogram 4.6'
      : isH3ImageGenerate ? 'MiniMax H3 Image'
      : isMossImageEditGenerate ? 'MOSS Image Edit' : 'FLUX 3 Klein'
    if (nativeOrderedImageReferences && state.modelOptions?.model_type !== params.model_type) {
      set({ promptEnhanceError: `${nativeImageModelLabel} settings are still loading. Try Generate again.` })
      return
    }
    const supportsNativeImageReferences = imageReferenceChoices.some(([, value]) => value === 'I')
    if (nativeOrderedImageReferences && state.imageRefs.length > 0 && !supportsNativeImageReferences) {
      set({ promptEnhanceError: `${nativeImageModelLabel} reference settings are still loading. Try Generate again.` })
      return
    }
    const effectiveImageRefType = isIdeogram46Image ? 'I' : isH3ImageGenerate
      ? (state.aspectRatio === 'auto' ? 'KI' : 'I')
      : nativeOrderedImageReferences
      ? (supportsNativeImageReferences ? (state.imageRefType === 'KI' ? 'KI' : 'I') : '')
      : state.imageRefType || (
          imageReferenceChoices.some(([, value]) => value.includes('K'))
            ? 'KI'
            : imageReferenceChoices.some(([, value]) => value === 'I')
              ? 'I'
              : imageReferenceChoices[0]?.[1] || ''
      )
    if (imageReferenceWorkflowActive && effectiveImageRefType && state.imageRefs.length > 0
      && !(state.studioVideoWorkflow === 'avatar' && params.image_start)) {
      const refPaths: string[] = []
      for (const file of state.imageRefs) {
        try {
          const result = await api.uploadImage(file)
          refPaths.push(result.path)
        } catch (e) {
          console.error('Failed to upload reference image:', e)
          if (isH3ImageGenerate || isIdeogram46Image) {
            set({ promptEnhanceError: 'A reference image could not be uploaded. Re-select it and try again.' })
            return
          }
          if (state.studioVideoWorkflow === 'avatar') {
            set({ promptEnhanceError: 'The Avatar anchor image could not be uploaded. Try selecting it again.' })
            return
          }
        }
      }
      if (refPaths.length > 0) {
        params.image_refs = refPaths
        params.remove_background_images_ref = state.removeBackgroundRefs ? 1 : 0
        // Merge image ref letter codes into video_prompt_type
        let vpt = isH3ImageGenerate ? '' : (params.video_prompt_type as string) || ''
        for (const letter of effectiveImageRefType) {
          if (!vpt.includes(letter)) vpt += letter
        }
        params.video_prompt_type = vpt
      }
    } else if (useStudioFrameInputs && params.image_refs && (params.image_refs as string[]).length > 0) {
      // Re-roll case: image_refs already populated from sidecar metadata
      params.remove_background_images_ref = params.remove_background_images_ref ?? 0
    } else {
      // No reference images attached for this submission. Strip any
      // image-ref letter codes from video_prompt_type that may have
      // persisted from an earlier task — without this, a user who
      // generates with refs once and then clears them gets stuck with
      // "I" (or other ref-letter codes) baked into the saved per-mode
      // params snapshot, which the backend rejects with "You must
      // provide at least one Reference Image". The backend has a
      // safety net that catches this too, but cleaning at the source
      // keeps the snapshot itself sensible.
      const vpt = (params.video_prompt_type as string) || ''
      if (vpt) {
        // Default ref letters used by Maestro when image refs are
        // present. If imageRefType is configured we trust that;
        // otherwise fall back to the conservative "I" — the most common
        // and the one we've actually observed leaking.
        const refLetters = state.imageRefType || 'I'
        let cleaned = vpt
        for (const letter of refLetters) {
          cleaned = cleaned.split(letter).join('')
        }
        if (cleaned !== vpt) {
          params.video_prompt_type = cleaned
        }
      }
      // Make sure no stale image_refs path list rides along either.
      if (params.image_refs !== undefined && (!params.image_refs || (params.image_refs as string[]).length === 0)) {
        delete params.image_refs
      }
    }

    if (nativeOrderedImageReferences) {
      const referencePaths = Array.isArray(params.image_refs)
        ? (params.image_refs as unknown[]).filter(
            (path): path is string => typeof path === 'string' && path.trim().length > 0,
          )
        : []
      if (referencePaths.length > 0 && !supportsNativeImageReferences) {
        set({ promptEnhanceError: `${nativeImageModelLabel} reference settings are still loading. Try Generate again.` })
        return
      }
      if (referencePaths.length > 0) {
        params.image_refs = referencePaths
        params.video_prompt_type = 'I'
      } else {
        delete params.image_refs
        params.video_prompt_type = ''
      }
    }

    let imageEditReceipt: StudioImageEditReceipt | undefined
    let submittedImageEditMask: StudioImageEditMask | undefined
    if (state.generationMode === 'image' && state.studioImageWorkflow === 'image_edit') {
      const editState = useStudioImageEdit.getState()
      const session = activeImageEditSession(editState)
      const source = session?.versions.find(asset => asset.id === session.sourceId)
      if (editState.maskPending) {
        set({ promptEnhanceError: 'The edit region is still being prepared.' })
        return
      }
      if (!session || !source || !selectedModelDefinition?.supports_image_edit_workspace) {
        set({ promptEnhanceError: 'Choose a source image and an Image Edit model.' })
        return
      }
      try {
        const instruction = String(params.prompt || '').trim()
        if (!instruction) {
          set({ promptEnhanceError: 'Describe the change to apply.' })
          return
        }
        const references = await Promise.all([source, ...session.references].map(imageEditAssetPath))
        const mask = editState.mask instanceof File
          ? await api.uploadImage(editState.mask, { reuseIdentical: true })
          : editState.mask
        const maskPath = mask && (mask.path || await imageEditAssetPath({
          id: mask.url, url: mask.url, label: 'edit-region.png',
        }))
        imageEditReceipt = {
          sessionId: session.id, source, original: session.versions[0], references: session.references,
          instruction, preserve: session.preserve,
          ...(mask ? { mask: { url: mask.url } } : {}),
        }
        if (!holdForQueue) submittedImageEditMask = editState.mask
        if (!instruction.startsWith('{') && !instruction.startsWith('```') && session.references.length) {
          params.prompt = instruction + '\n\n' + imageEditReferenceNotes(session.references)
        }
        Object.assign(params, {
          video_prompt_type: 'I', image_prompt_type: '',
          image_refs: references, image_mask: maskPath || undefined,
          image_start: undefined, image_end: undefined, image_guide: undefined,
          video_source: undefined, video_guide: undefined, video_mask: undefined,
          generation_engine: 'native',
          spatial_upsampling: '', temporal_upsampling: '', film_grain_intensity: 0,
          remove_background_images_ref: 0,
          custom_settings: { ...(params.custom_settings as Record<string, unknown> | undefined),
            ideogram46_match_source: true, ideogram46_snapback: session.preserve },
          _studio_image_edit: imageEditReceipt,
        })
      } catch (error) {
        set({ promptEnhanceError: error instanceof Error ? error.message : 'Could not prepare the image edit.' })
        return
      }
    } else {
      delete params._studio_image_edit
    }

    if (state.generationMode === 'video' && state.studioVideoWorkflow === 'avatar') {
      const startPaths = Array.isArray(params.image_start) ? params.image_start : [params.image_start]
      const referencePaths = Array.isArray(params.image_refs) ? params.image_refs : []
      const anchorPath = [...startPaths, ...referencePaths].find(path => typeof path === 'string' && path.trim())
      if (!anchorPath) {
        set({ promptEnhanceError: 'Avatar needs an uploaded anchor image before generation.' })
        return
      }
      const multiSpeaker = isMultiSpeakerAvatarModel(selectedModelDefinition)
      // The model's native Anchor Reference Image contract, rather than hidden
      // Frames/end/control inputs inherited from a previously opened workflow.
      Object.assign(params, {
        image_refs: [anchorPath], video_prompt_type: 'KI', image_prompt_type: '',
        image_start: undefined, image_end: undefined, frames_positions: undefined,
        video_source: undefined, video_guide: undefined, video_mask: undefined,
        remove_background_images_ref: 0,
        audio_prompt_type: multiSpeaker ? 'AB' : 'A',
        audio_guide2: multiSpeaker ? params.audio_guide2 : undefined,
        speakers_locations: multiSpeaker
          ? params.speakers_locations ?? DEFAULT_AVATAR_SPEAKER_LOCATIONS : undefined,
        audio_guide3: undefined, audio_guide4: undefined, audio_guide5: undefined, audio_guide6: undefined,
      })
    }

    // Optional LTX ID-LoRA voice reference. H3 Omni audio references use
    // their native References manifest and must never leak through here.
    const selectedStudioModel = state.models.find(
      model => model.model_type === state.params.model_type,
    )
    const useLtxVoiceReference = useStudioFrameInputs
      && state.studioVideoWorkflow === 'frames'
      && _isStudioLtxVideoModel(selectedStudioModel)
      && state.servicesConfig?.voice_reference_enabled === true
    if (useLtxVoiceReference && state.directorVoiceRef) {
      let vrPath = state.directorVoiceRefPath
      if (!vrPath) {
        try {
          const uploaded = await api.uploadAudio(state.directorVoiceRef)
          vrPath = uploaded.path
          set({ directorVoiceRefPath: vrPath })
        } catch { /* skip */ }
      }
      if (vrPath) {
        params.voice_reference = vrPath
        params.identity_guidance_scale = state.directorIdentityGuidanceScale
      }
    } else {
      delete params.voice_reference
      delete params.identity_guidance_scale
    }

    const continuationRuntimeFrames = (
      Number(params.video_length || 0) + continuationSourceContextFrames
    )
    const h3WindowStoryboardActive = (
      state.generationMode === 'video'
      && state.modelOptions?.sliding_window_auto_prompt_pacing === true
      && params.minimax_h3_multi_window === true
      && params.minimax_h3_window_storyboard !== false
      && state.params.image_mode !== 2
      && continuationRuntimeFrames > Number(params.sliding_window_size || 0)
    )
    const h3ReferenceSequenceActive = (
      state.generationMode === 'video'
      && isOmniReference
      && params.minimax_h3_reference_sequence === true
      && Number(params.video_length || 0) > Number(
        effectiveH3SequenceClipFrames
        || state.modelOptions?.frames_maximum
        || 0,
      )
    )
    const h3ManualReferenceSequence = (
      state.generationMode === 'video'
      && isOmniReference
      && params.minimax_h3_reference_sequence === true
      && params.minimax_h3_sequence_prompt_mode === 'manual'
    )
    const h3ManualFirstLastSequence = (
      state.generationMode === 'video'
      && isH3Model
      && !isOmniReference
      && params.minimax_h3_multi_window === true
      && params.minimax_h3_window_storyboard === false
      && continuationRuntimeFrames > Number(params.sliding_window_size || 0)
    )
    const h3PlanActive = h3WindowStoryboardActive || (
      h3ReferenceSequenceActive && !h3ManualReferenceSequence
    )
    if (
      h3WindowStoryboardActive
      && state.studioVideoWorkflow === 'frames'
      && isH3Model
      && !isOmniReference
      && state.h3WindowPlan
      && !h3SlidingWindowPlanMatchesTiming(state.h3WindowPlan, {
        sourcePrompt: String(params.prompt || ''),
        modelType: String(params.model_type || ''),
        resolution: String(params.resolution || ''),
        totalFrames: Number(params.video_length || 0),
        windowFrames: Number(params.sliding_window_size || 0),
        overlapFrames: Number(params.sliding_window_overlap || 0),
        discardFrames: Number(params.sliding_window_discard_last_frames || 0),
        cameraCoverage: String(params.minimax_h3_camera_coverage || 'auto'),
      })
    ) {
      set({promptEnhanceError: 'The reviewed H3 window prompts no longer match the current Frames timing. Press Enhance to rebuild the plan before generating.'})
      return
    }
    if (h3ManualFirstLastSequence) {
      params.minimax_h3_window_storyboard = false
      params.h3_window_prompts = h3ManualFirstLastPrompts ?? []
      delete params.h3_window_plan_signature
      delete params.h3_window_plan
    } else if (h3ManualReferenceSequence) {
      delete params.minimax_h3_window_storyboard
      params.h3_window_prompts = h3ManualSequencePrompts ?? []
      delete params.h3_window_plan_signature
      delete params.h3_window_plan
    } else if (state.modelOptions?.sliding_window_auto_prompt_pacing === true) {
      params.minimax_h3_window_storyboard = h3WindowStoryboardActive
      if (h3WindowStoryboardActive && !deferredEnhance && state.h3WindowPlan) {
        params.h3_window_prompts = state.h3WindowPlan.windows.map(window => window.prompt)
        params.h3_window_plan_signature = state.h3WindowPlan.signature
        params.h3_window_plan = state.h3WindowPlan
        params._h3_window_plan_reviewed = true
      } else {
        delete params.h3_window_prompts
        delete params.h3_window_plan_signature
        delete params.h3_window_plan
      }
    } else if (h3ReferenceSequenceActive) {
      delete params.minimax_h3_window_storyboard
      if (!deferredEnhance && state.h3WindowPlan?.plan_kind === 'reference_sequence') {
        params.h3_window_prompts = state.h3WindowPlan.windows.map(window => window.prompt)
        params.h3_window_plan_signature = state.h3WindowPlan.signature
        params.h3_window_plan = state.h3WindowPlan
        params._h3_window_plan_reviewed = true
      } else {
        delete params.h3_window_prompts
        delete params.h3_window_plan_signature
        delete params.h3_window_plan
      }
    } else {
      delete params.minimax_h3_window_storyboard
      delete params.h3_window_prompts
      delete params.h3_window_plan_signature
      delete params.h3_window_plan
    }
    if (isPikaFlex && !params.minimax_h3_multi_window && !params.minimax_h3_reference_sequence
      && state.studioVideoWorkflow !== 'extend') clearPikaFlexSequenceFields(params)

    // Editor operations belong only to their explicit edit/tool submission
    // handlers above. Generic generation can be used to create helper images
    // while configuring Recast/Edit Anything, so it must never inherit the
    // pending operation merely from stale workflow state.
    const clientSubmissionId = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
    delete params._viggle_prepare_only
    if (state.params.model_type === 'viggle_animate') {
      const editedFrame = state.params._viggle_edited_frame
      const hasCharacter = !!state.params.viggle_character?.reference_path
      if (!params.video_guide || !(state.params.viggle_character ? hasCharacter : editedFrame)) {
        set({promptEnhanceError: 'Viggle needs a control video and a character image or an edited frame.'})
        return
      }
      if (!viggleSourceReady(state.params, state.activeWorkspace)) {
        set({promptEnhanceError: 'Wait for the control video to finish checking, or retry its check in Animate.'})
        return
      }
      const selection = viggleTimeline(state.params, state.activeWorkspace)
      if (selection.length > 0) {
        Object.assign(params, {_viggle_trim_start: selection.start, _viggle_trim_end: selection.end,
          _viggle_frame_seconds: selection.frame,
          video_length: (state.params._duration_planning_mode ?? 'auto') === 'auto'
            ? Math.max(1, Math.floor(selection.length * 24 + 0.000001))
            : Math.min(Number(params.video_length) || 124, Math.max(1, Math.floor(selection.length * 24 + 0.000001)))})
      }
      Object.assign(params, {prompt: 'Viggle Animate', image_refs: editedFrame ? [editedFrame] : [],
        image_start: undefined, image_end: undefined, video_source: undefined, frames_positions: undefined,
        video_prompt_type: 'IVU', image_prompt_type: '', image_mode: 0,
        override_attention: '',
        num_inference_steps: 3, flow_shift: 3, sample_solver: 'euler', guidance_scale: 1,
        sliding_window_size: 124, sliding_window_overlap: 18, sliding_window_discard_last_frames: 0,
        multi_prompts_gen_type: 2, activated_loras: [], loras_multipliers: '',
        remove_background_images_ref: 0, image_refs_relative_size: 100, force_fps: '24',
        minimax_h3_turbo_mode: false, custom_settings: {}})
    } else {
      delete params.viggle_character
      delete params._viggle_prepared
    }
    const pendingJobId = `pending-${clientSubmissionId}`
    if (((state.modelOptions?.model_type === params.model_type
      && state.modelOptions?.experimental_loras_available === true)
      || String(params.model_type || '').startsWith('minimax_h3_fasth3')
      || isPikaFlexModelType(String(params.model_type || ''), state.modelOptions))
      && params.minimax_h3_experimental_loras !== true) {
      // Keep saved choices in the form, but never apply them while opt-in is off.
      params.activated_loras = []
      params.loras_multipliers = ''
    }
    delete params._editor_operation_id
    params._client_submission_id = clientSubmissionId
    const newJob: GenerationJob = {
      id: pendingJobId,
      generationDetails: captureGenerationDetails(params, state.activeWorkspace),
      showInGallery: !holdForQueue,
      status: holdForQueue ? 'held' : 'queued',
      progress: 0,
      step: 0,
      totalSteps: 0,
      phase: '',
      message: holdForQueue
        ? 'Preparing queue entry...'
        : h3PlanActive
        ? 'Submitting reviewed H3 prompts...'
        : h3ManualReferenceSequence
          ? 'Preparing H3 manual sequence...'
          : 'Submitting...',
      outputFiles: [],
      error: null,
      oomInfo: null,
      preview: null,
      previewNotice: null,
    }

    set(s => ({
      isGenerating: holdForQueue ? s.isGenerating : true,
      jobs: [newJob, ...s.jobs],
    }))

    try {
      const {
        job_id,
        status: submittedStatus,
        h3_window_plan,
        ltx_window_plan,
      } = await api.submitGeneration(params, holdForQueue)

      if (imageEditReceipt) {
        useStudioImageEdit.getState().track(job_id, imageEditReceipt, params.workspace as string | undefined, submittedImageEditMask)
      }
      clearCapturedEnhancement()
      // Also remember steps used by an applied recipe or restored output,
      // without re-saving the rest of that job's working state.
      _rememberInferenceSteps(get, set, String(params.model_type || ''), params.num_inference_steps)

      if (h3_window_plan) {
        const planFps = state.modelOptions?.fps ?? 24
        const effectiveWindowFrames = h3_window_plan.effective_window_frames
          || h3_window_plan.window_frames
        if (h3_window_plan.plan_kind === 'reference_sequence') {
          set(s => ({
            h3WindowPlan: h3_window_plan,
            slidingWindowSeconds: effectiveWindowFrames / planFps,
            params: {
              ...s.params,
              minimax_h3_sequence_clip_frames: effectiveWindowFrames,
            },
          }))
        } else {
          set(s => ({
            h3WindowPlan: h3_window_plan,
            slidingWindowSeconds: effectiveWindowFrames / planFps,
            params: { ...s.params, sliding_window_size: effectiveWindowFrames },
          }))
        }
      }
      if (ltx_window_plan) {
        const isManualPlan = ltx_window_plan.planned_by === 'manual'
        set(s => ({
          params: {
            ...s.params,
            prompt: ltx_window_plan.window_prompts.join('\n'),
            ltx_window_prompts: ltx_window_plan.window_prompts,
            _ltx_original_prompt: isManualPlan
              ? undefined
              : ltx_window_plan.source_prompt,
          },
        }))
      }

      // Update the job with its server-assigned ID
      set(s => ({
        jobs: s.jobs.map(j => j.id === pendingJobId ? {
          ...j,
          id: job_id,
          status: submittedStatus,
          message: submittedStatus === 'held' ? 'Ready - waiting for Start Queue' : 'Queued...',
          h3WindowPlan: h3_window_plan ?? null,
        } : j),
      }))

      // Poll for status on this specific job
      let stopPolling = () => {}
      stopPolling = _startGenerationJobStatusPolling(
        () => get().jobs.some(j => j.id === job_id),
        async () => {
        try {
          const status = await api.fetchJobStatus(job_id)

          const current = get().params
          if (status.viggle_preparation && current.model_type === 'viggle_animate'
            && current._viggle_prepared?.signature !== status.viggle_preparation.signature
            && vigglePreparationKey(current.video_guide, current.viggle_character, current.seed)
              === vigglePreparationKey(params.video_guide, params.viggle_character, params.seed)) {
            // An automatic run also exposes its prepared frame, without
            // replacing newer character/appearance choices made during the job.
            set(s => ({params: {...s.params, _viggle_prepared: status.viggle_preparation!,
              _viggle_edited_frame: status.viggle_preparation!.image_path}}))
          }

          set(s => ({
            jobs: s.jobs.map(j => j.id !== job_id ? j : {
              ...j,
              status: status.status,
              progress: status.progress / 100,
              step: status.step,
              totalSteps: status.total_steps,
              phase: status.phase,
              message: status.message,
              outputFiles: status.output_files,
              finishingWarnings: status.finishing_warnings ?? j.finishingWarnings,
              generationDetails: status.generation_details ?? j.generationDetails,
              error: status.error,
              oomInfo: status.oom_info ?? null,
              h3WindowPlan: status.h3_window_plan ?? j.h3WindowPlan ?? null,
              enhancement: status.enhancement ?? j.enhancement,
              ..._adaptiveEtaJobFields(status),
              ..._previewJobFields(status),
            }),
          }))

          // Refresh gallery during generation to show sliding window progress
          if (status.status === 'running') {
            get().refreshOutputs()
          }

          if (['completed', 'failed', 'cancelled'].includes(status.status)) {
            useStudioImageEdit.getState().finish(job_id, status.status === 'completed' ? status.output_files : [])
          }
          if (status.status === 'completed') {
            stopPolling()
            // Completed job — remove the placeholder, real output now in gallery
            set(s => {
              const remaining = s.jobs.filter(j => j.id !== job_id || !!j.enhancement || !!j.finishingWarnings?.length)
              return {
                jobs: remaining,
                isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
              }
            })
            get().loadOutputs()
          } else if (status.status === 'failed' || status.status === 'cancelled') {
            stopPolling()
            // Keep the failed/cancelled job in the queue so its placeholder
            // card stays visible with the error message. User dismisses via
            // the X button on the tile.
            set(s => ({
              isGenerating: s.jobs.some(j => j.id !== job_id && (j.status === 'running' || j.status === 'queued')),
            }))
          }
        } catch (e) {
          console.error('Status poll error:', e)
        }
      })

    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Generation failed'
      // A mobile/Tailscale connection can drop after the backend accepted
      // the request but before fetch receives its small JSON response. Recover
      // that exact job by the browser-generated submission ID instead of
      // showing a false failure while the real generation continues.
      set(s => ({
        jobs: s.jobs.map(job => job.id === pendingJobId ? {
          ...job,
          message: 'Connection interrupted - checking whether Maestro accepted the job...',
        } : job),
      }))
      for (const delayMs of [0, 400, 800, 1600]) {
        if (delayMs > 0) {
          await new Promise(resolve => window.setTimeout(resolve, delayMs))
        }
        try {
          const active = await api.fetchActiveJobs()
          const accepted = active.jobs.find(job => (
            job.client_submission_id === clientSubmissionId

          ))
          if (accepted) {
            clearCapturedEnhancement()
            set(s => ({
              jobs: s.jobs.filter(job => job.id !== pendingJobId),
            }))
            await get().reconnectJobs()
            return
          }
        } catch { /* retry transient browser/Tailscale disconnects */ }
      }
      // Submit itself failed (pre-queue). Convert the placeholder to a failed
      // state in place so the user sees what happened, rather than making the
      // tile disappear and leaving them to wonder.
      set(s => ({
        jobs: s.jobs.map(j => j.id === pendingJobId ? { ...j, status: 'failed', message: msg, error: msg } : j),
        isGenerating: s.jobs.some(j => j.id !== pendingJobId && (j.status === 'running' || j.status === 'queued')),
      }))
    }
  },

  startStudioQueue: async () => {
    const result = await api.startStudioQueue()
    if (result.job_ids.length === 0) return
    const released = new Set(result.job_ids)
    set(s => ({
      jobs: s.jobs.map(job => released.has(job.id)
        ? { ...job, status: 'queued', message: 'Queued' }
        : job),
      isGenerating: true,
    }))
  },

  stopGeneration: (jobId) => {
    const targets = get().jobs.filter(j => (!jobId || j.id === jobId)
      && ['held', 'queued', 'running'].includes(j.status))
    targets.forEach(job => {
      void api.cancelJob(job.id).catch(error => {
        console.error('Cancel failed:', error)
        void get().reconnectJobs()
      })
    })
    const ids = new Set(targets.map(job => job.id))
    set(s => {
      const jobs = s.jobs.map(j => ids.has(j.id)
        ? {...j, status: 'cancelled' as const, phase: '', message: 'Cancelled'} : j)
      return {jobs, isGenerating: jobs.some(j => j.status === 'queued' || j.status === 'running')}
    })
  },

  // Persist dismissal so saved failures and enhancement jobs stay dismissed.
  dismissJob: (jobId) => {
    if (get().jobs.find(j => j.id === jobId) && !jobId.startsWith('pending-') && !jobId.includes('-fail-')) {
      void api.dismissJob(jobId).catch(error => {
        console.error('Could not dismiss saved job:', error)
        void get().reconnectJobs()
      })
    }
    set(s => {
      const remaining = s.jobs.filter(j => j.id !== jobId)
      return {
        jobs: remaining,
        isGenerating: remaining.some(j => j.status === 'running' || j.status === 'queued'),
      }
    })
  },

  clearCompletedJobs: async () => {
    const snapshot = get()
    const completedJobs = snapshot.jobs.filter(job => job.status === 'completed')
    const completedProjects = snapshot.directorQueue?.entries.filter(entry => entry.status === 'completed') || []
    const clearedJobs = new Set<string>()
    const clearedProjects = new Set<string>()
    let failed = 0
    // Only clear the history selected at click time. Leave newly completed
    // work, failed/cancelled jobs, media files, and Director projects intact.
    // Sequential requests avoid flooding the server with a long history.
    for (const job of completedJobs) {
      if (get().jobs.find(current => current.id === job.id)?.status !== 'completed') continue
      try {
        if (job.enhancement) await api.dismissJob(job.id)
        clearedJobs.add(job.id)
      } catch { failed++ }
    }
    for (const entry of completedProjects) {
      if (get().directorQueue?.entries.find(current => current.id === entry.id)?.status !== 'completed') continue
      try {
        await api.deleteDirectorQueueEntry(entry.id, true)
        clearedProjects.add(entry.id)
      } catch { failed++ }
    }
    set(s => ({
      jobs: s.jobs.filter(job => job.status !== 'completed' || !clearedJobs.has(job.id)),
      directorQueue: s.directorQueue ? {...s.directorQueue,
        entries: s.directorQueue.entries.filter(entry => entry.status !== 'completed' || !clearedProjects.has(entry.id)),
      } : null,
      directorQueueEditingEntryId: s.directorQueueEditingEntryId && clearedProjects.has(s.directorQueueEditingEntryId)
        ? null : s.directorQueueEditingEntryId,
    }))
    if (failed) throw new Error(`Could not clear ${failed} completed ${failed === 1 ? 'entry' : 'entries'}. Please try again.`)
  },

  reconnectJobs: async (confirmedJob) => {
    // Pipeline polling and startup recovery can request the same snapshot at
    // once. Serialize those reads so a child job is adopted and polled once.
    if (!confirmedJob && _jobsReconnectTask) {
      await _jobsReconnectTask
      return
    }
    let resolveReconnectTask!: () => void
    const reconnectTask = new Promise<void>(resolve => { resolveReconnectTask = resolve })
    // Accepted retries have no discovery request and can be adopted at once.
    // A slower in-flight snapshot rechecks current IDs before adding jobs.
    if (!confirmedJob) _jobsReconnectTask = reconnectTask
    // Restore active work and saved enhancement history without replaying
    // notifications for jobs that already ended before this browser connected.
    try {
      // A retry response is already authoritative. Do not delay its visible
      // acceptance or polling behind another request for queue history.
      const data = confirmedJob ? {jobs: []} : await api.fetchActiveJobs()
      const presentIds = new Set(data.jobs.map(job => job.job_id))
      const detachedEdits = confirmedJob ? [] : Object.keys(useStudioImageEdit.getState().pending)
        .filter(id => !presentIds.has(id))
      const detachedStatuses = await Promise.allSettled(detachedEdits.map(api.fetchJobStatus))
      const settledEdits = detachedStatuses.flatMap(result => result.status === 'fulfilled' ? [result.value] : [])
      for (const job of [...data.jobs, ...settledEdits]) {
        if (['completed', 'error', 'failed', 'cancelled', 'stopped'].includes(job.status)) {
          useStudioImageEdit.getState().finish(job.job_id, job.status === 'completed' ? job.output_files ?? [] : [])
        }
      }
      if (data.jobs.length > 0 || confirmedJob) {
        const existingIds = new Set(get().jobs.map(j => j.id))
        const newJobs: GenerationJob[] = data.jobs
          .filter(j => !existingIds.has(j.job_id))
          .map(j => ({
            id: j.job_id,
            restoredFromHistory: true,
            showInGallery: j.show_in_gallery === true,
            kind: j.kind || 'generation',
            status: j.status as GenerationJob['status'],
            progress: j.progress / 100,
            step: j.step,
            totalSteps: j.total_steps,
            phase: j.phase,
            message: j.message,
            outputFiles: j.output_files,
            finishingWarnings: j.finishing_warnings,
            generationDetails: j.generation_details,
            error: j.error,
            ..._directorJobFields(j),
            oomInfo: (j as { oom_info?: import('../types').OomInfo | null }).oom_info ?? null,
            h3WindowPlan: j.h3_window_plan ?? null,
            enhancement: j.enhancement,
            ..._adaptiveEtaJobFields(j),
            ..._previewJobFields(j),
          }))
        // A successful retry is already accepted even if the history refresh
        // fails or is briefly stale. Publish and poll that confirmed job too.
        if (confirmedJob && !existingIds.has(confirmedJob.id) && !newJobs.some(job => job.id === confirmedJob.id)) {
          newJobs.push(confirmedJob)
        }
        if (newJobs.length > 0) {
          set(s => ({
            jobs: [...s.jobs, ...newJobs],
            isGenerating: [...s.jobs, ...newJobs].some(
              j => j.status === 'queued' || j.status === 'running',
            ),
          }))
          // Saved terminal entries remain available for review, but only
          // unfinished work needs polling (and future terminal notifications).
          const activeJobs = newJobs.filter(job =>
            job.status === 'held' || job.status === 'queued' || job.status === 'running')
          activeJobs.forEach(job => {
            let stopPolling = () => {}
            stopPolling = _startGenerationJobStatusPolling(
              () => get().jobs.some(j => j.id === job.id
                && (j.status === 'held' || j.status === 'queued' || j.status === 'running')),
              async () => {
              try {
                const status = await api.fetchJobStatus(job.id)
                set(s => ({
                  jobs: s.jobs.map(j => j.id !== job.id ? j : {
                    ...j,
                    showInGallery: status.show_in_gallery ?? j.showInGallery,
                    kind: status.kind || j.kind,
                    status: status.status,
                    progress: status.progress / 100,
                    step: status.step,
                    totalSteps: status.total_steps,
                    phase: status.phase,
                    message: status.message,
                    outputFiles: status.output_files,
                    finishingWarnings: status.finishing_warnings ?? j.finishingWarnings,
                    generationDetails: status.generation_details ?? j.generationDetails,
                    error: status.error,
                    ..._directorJobFields(status),
                    oomInfo: status.oom_info ?? null,
                    h3WindowPlan: status.h3_window_plan ?? j.h3WindowPlan ?? null,
              enhancement: status.enhancement ?? j.enhancement,
                    ..._adaptiveEtaJobFields(status),
                    ..._previewJobFields(status),
                  }),
                }))
                if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
                  useStudioImageEdit.getState().finish(job.id, status.status === 'completed' ? status.output_files : [])
                  stopPolling()
                  set(s => {
                    const remaining = s.jobs.filter(j => j.id !== job.id || j.status === 'failed' || j.status === 'cancelled' || !!j.enhancement || !!j.finishingWarnings?.length)
                    return {
                      jobs: remaining,
                      isGenerating: remaining.some(
                        j => j.status === 'queued' || j.status === 'running',
                      ),
                    }
                  })
                  get().loadOutputs()
                }
              } catch {
                // Job may have been cleaned up
                stopPolling()
                set(s => {
                  const remaining = s.jobs.filter(j => j.id !== job.id || !!j.enhancement)
                  return {
                    jobs: remaining,
                    isGenerating: remaining.some(
                      j => j.status === 'queued' || j.status === 'running',
                    ),
                  }
                })
              }
            })
          })
          console.log(`[Queue] Restored ${newJobs.length} job(s), ${activeJobs.length} active`)
        }
      }
    } catch {
      // Backend might not have the endpoint yet, silently ignore
    } finally {
      if (_jobsReconnectTask === reconnectTask) _jobsReconnectTask = null
      resolveReconnectTask()
    }
  },

  // LoRA state
  availableLoras: [],
  lorasLoading: false,
  loraWeights: {},
  loraIdByFilename: {},
  filenameByLoraId: {},

  /**
   * Refresh the lora_id ↔ filename maps from /api/v1/loras/installed.
   * Called once at boot (from loadModels) and again whenever LoRAs may
   * have been added/removed (after CivitAI download, scan, etc.).
   *
   * Side effect: runs reconciliation against the persisted savedLoraPerMode.
   * If a saved filename no longer exists on disk but the snapshot lora_id
   * resolves to a different filename in the fresh map, the rename is
   * applied transparently — that's the LoRA-version-update flow.
   */
  refreshLoraIdMap: async () => {
    try {
      const { loras } = await api.fetchInstalledLoras()
      const byFilename: Record<string, string> = {}
      const byLoraId: Record<string, string> = {}
      for (const l of loras) {
        if (!l.lora_id || !l.filename) continue
        byFilename[l.filename] = l.lora_id
        // If two files share a lora_id (rare — user kept v1 + v2 side by
        // side), the last one wins. Reconciliation will prefer whichever
        // matches the saved filename.
        byLoraId[l.lora_id] = l.filename
      }
      // Reconcile: rewrite stale filenames in savedLoraPerMode using the
      // snapshot loaded from localStorage (lora_id → filename-at-save-time).
      const s = get()
      const snapshot = s._loraFilenameSnapshotAtLoad || {}
      const reconciled: typeof s.savedLoraPerMode = {}
      let changed = false
      for (const [mode, blob] of Object.entries(s.savedLoraPerMode)) {
        if (!blob) continue
        const renameFilename = (fname: string): string | null => {
          if (byFilename[fname]) return fname  // still on disk, no change
          // Stale: look up its lora_id in snapshot, then current filename in fresh map.
          // Walk snapshot backwards (lora_id → fname) to find the lora_id this filename had.
          let foundId: string | null = null
          for (const [id, snapFname] of Object.entries(snapshot)) {
            if (snapFname === fname) { foundId = id; break }
          }
          if (foundId && byLoraId[foundId]) {
            changed = true
            return byLoraId[foundId]  // renamed
          }
          // LoRA was deleted entirely.
          changed = true
          return null
        }
        const newActivated = (blob.activated_loras || [])
          .map(renameFilename)
          .filter((x): x is string => x !== null)
        const newWeights: Record<string, number[]> = {}
        for (const [fname, w] of Object.entries(blob.loraWeights || {})) {
          const renamed = renameFilename(fname)
          if (renamed) newWeights[renamed] = w
        }
        const newAvailable = (blob.availableLoras || [])
          .map(renameFilename)
          .filter((x): x is string => x !== null)
        reconciled[mode as GenerationMode] = {
          ...blob,
          activated_loras: newActivated,
          loraWeights: newWeights,
          availableLoras: newAvailable,
        }
      }
      if (changed) {
        // Also rewrite the in-memory runtime state if its keys are stale
        const renameRuntimeFilename = (fname: string): string | null => {
          if (byFilename[fname]) return fname
          let foundId: string | null = null
          for (const [id, snapFname] of Object.entries(snapshot)) {
            if (snapFname === fname) { foundId = id; break }
          }
          if (foundId && byLoraId[foundId]) return byLoraId[foundId]
          return null
        }
        const curActivated = (s.params.activated_loras || [])
          .map(renameRuntimeFilename)
          .filter((x): x is string => x !== null)
        const curWeights: Record<string, number[]> = {}
        for (const [fname, w] of Object.entries(s.loraWeights || {})) {
          const renamed = renameRuntimeFilename(fname)
          if (renamed) curWeights[renamed] = w
        }
        set(state => ({
          loraIdByFilename: byFilename,
          filenameByLoraId: byLoraId,
          savedLoraPerMode: reconciled,
          params: { ...state.params, activated_loras: curActivated },
          loraWeights: curWeights,
        }))
        // Persist the reconciled state so next boot doesn't need to redo it.
        const ns = get()
        _saveSettings({
          generationMode: ns.generationMode,
          selectedModelPerMode: ns.selectedModelPerMode,
          savedParamsPerMode: ns.savedParamsPerMode,
          savedLoraPerMode: ns.savedLoraPerMode,
          savedPromptPerMode: ns.savedPromptPerMode,
        }, byFilename)
      } else {
        set({ loraIdByFilename: byFilename, filenameByLoraId: byLoraId })
      }
      // Fire-and-forget: kick off an update check, debounced server-side
      // by a 24h staleness window. If the manifest is fresh, the backend
      // returns immediately without hitting CivitAI; if stale, it walks
      // the library and refreshes badges in the background. The user's
      // current LoraSelector instance will pick up new badges on its
      // next /details fetch (mode change or refresh).
      api.checkLoraUpdates(false).catch(() => {
        // Network failures here are non-fatal — the manual "Check" button
        // in the LoraSelector remains available for retries.
      })
    } catch {
      // Non-fatal. Persistence will keep using filename-keyed legacy shape
      // until the map populates on a subsequent attempt.
    }
  },

  loadLoras: async (modelType) => {
    const seq = ++_loraLoadSeq
    set({ lorasLoading: true })
    try {
      const data = await api.fetchLoras(modelType)
      if (seq !== _loraLoadSeq || get().params.model_type !== modelType) return
      set({ availableLoras: data.loras, lorasLoading: false })
    } catch {
      if (seq !== _loraLoadSeq || get().params.model_type !== modelType) return
      set({ availableLoras: [], lorasLoading: false })
    }
  },

  toggleLora: (filename) => {
    const { params, loraWeights, modelOptions, generationMode, editSubMode } = get()
    const current = [...params.activated_loras]
    const idx = current.indexOf(filename)
    const newWeights = { ...loraWeights }
    // SCAIL-2 Recast is intentionally a single-phase pipeline even though
    // the shared Wan model family advertises support for up to three phases.
    const recastSinglePhase = generationMode === 'avatar' && editSubMode === 'recast'
    const phases = recastSinglePhase ? 1 : Math.max(1, modelOptions?.guidance_max_phases ?? 1)
    const managedTurboFilenames = new Set(
      modelOptions?.minimax_h3_turbo?.presets?.map(preset => preset.filename)
      || (modelOptions?.minimax_h3_turbo?.filename
        ? [modelOptions.minimax_h3_turbo.filename]
        : []),
    )
    const removedTurboPreset = idx >= 0 && managedTurboFilenames.has(filename)

    if (idx >= 0) {
      current.splice(idx, 1)
      delete newWeights[filename]
    } else {
      current.push(filename)
      newWeights[filename] = Array(phases).fill(1.0)
    }

    // Serialize multipliers
    const multipliers = current.map(name => {
      const w = newWeights[name] || [1.0]
      return Array.from(
        { length: phases },
        (_, i) => w[i] ?? w[w.length - 1] ?? 1.0,
      ).map(v => v.toFixed(2)).join(';')
    }).join(' ')

    set(s => ({
      loraWeights: newWeights,
      params: {
        ...s.params,
        activated_loras: current,
        loras_multipliers: multipliers,
        ...(removedTurboPreset ? { minimax_h3_turbo_mode: false } : {}),
      },
    }))
    rememberNativeLoras(get())
    // Persist LoRA state
    const s = get()
    const mode = s.generationMode
    const updatedLoraPerMode = {
      ...s.savedLoraPerMode,
      [mode]: { activated_loras: current, loras_multipliers: multipliers, loraWeights: newWeights, availableLoras: s.availableLoras },
    }
    const updatedParamsPerMode = removedTurboPreset
      ? {
          ...s.savedParamsPerMode,
          [mode]: {
            ...(s.savedParamsPerMode[mode] || {}),
            minimax_h3_turbo_mode: false,
          },
        }
      : s.savedParamsPerMode
    set({
      savedLoraPerMode: updatedLoraPerMode,
      savedParamsPerMode: updatedParamsPerMode,
    })
    _saveSettings({ generationMode: mode, selectedModelPerMode: s.selectedModelPerMode, savedParamsPerMode: updatedParamsPerMode, savedLoraPerMode: updatedLoraPerMode, savedPromptPerMode: s.savedPromptPerMode }, s.loraIdByFilename)
  },

  ensureTransitionLoraForBlend: async () => {
    const state = get()
    const modelType = state.params.model_type as string
    // Only applies to LTX-2 family models — the LoRA is trained for LTX-2.3
    if (!modelType || !modelType.startsWith('ltx2')) return

    const HF_URL = 'https://huggingface.co/valiantcat/LTX-2.3-Transition-LORA'
    const matchesTransitionLora = (name: string) => /transition/i.test(name)

    try {
      // Step 1: check if already installed
      let { loras } = await api.fetchLoras(modelType)
      let transitionFilename = loras.find(matchesTransitionLora)

      // Step 2: if not installed, trigger HF download
      if (!transitionFilename) {
        console.log('[Blend] Transition LoRA not found locally — downloading from HuggingFace')
        let result: { filename: string } | null = null
        try {
          result = await api.importHuggingFaceLora(HF_URL)
        } catch (e) {
          console.error('[Blend] Transition LoRA download request failed:', e)
          return
        }
        // Poll the LoRA list until the new file appears (download runs in
        // a backend thread). Cap at ~3 min total.
        const expectedFilename = result?.filename
        for (let i = 0; i < 90; i++) {
          await new Promise(r => setTimeout(r, 2000))
          const refreshed = await api.fetchLoras(modelType)
          loras = refreshed.loras
          const found = expectedFilename
            ? loras.find(l => l === expectedFilename || matchesTransitionLora(l))
            : loras.find(matchesTransitionLora)
          if (found) { transitionFilename = found; break }
        }
        if (!transitionFilename) {
          console.warn('[Blend] Transition LoRA download did not complete in time — skipping auto-activation')
          return
        }
        console.log(`[Blend] Transition LoRA ready: ${transitionFilename}`)
        // Refresh the in-store available LoRA list so the UI shows the new file
        try { await get().loadLoras(modelType) } catch { /* non-fatal */ }
      }

      // Step 3: ensure it's in activated_loras (but don't toggle-off if it
      // happens to already be there)
      const activated = (get().params.activated_loras as string[]) || []
      if (!activated.includes(transitionFilename)) {
        get().toggleLora(transitionFilename)
        console.log(`[Blend] Auto-activated transition LoRA: ${transitionFilename}`)
      }
    } catch (e) {
      console.error('[Blend] ensureTransitionLoraForBlend failed:', e)
    }
  },

  ensureEditAnythingLora: async () => {
    const state = get()
    const modelType = state.params.model_type as string
    if (!modelType || !modelType.startsWith('ltx2')) return

    const HF_URL = 'https://huggingface.co/Alissonerdx/LTX-LoRAs'
    // Must match EDIT_ANYTHING_LORA_FILENAME in app/launch.py. The endpoint
    // will activate this server-side regardless of the client's LoRA list,
    // so we only need to ensure the file is present on disk before the
    // user hits Generate.
    const EDIT_ANYTHING_FILENAME =
      'ltx23_edit_anything_global_rank128_v1_9000steps_adamw.safetensors'
    const matchesEditAnything = (name: string) =>
      name === EDIT_ANYTHING_FILENAME ||
      /edit_anything.*9000steps/i.test(name)

    try {
      const { loras } = await api.fetchLoras(modelType)
      const already = loras.find(matchesEditAnything)
      if (already) return

      console.log('[EditAnything] LoRA not found locally — downloading from HuggingFace')
      try {
        await api.importHuggingFaceLora(HF_URL, undefined, EDIT_ANYTHING_FILENAME)
      } catch (e) {
        console.error('[EditAnything] LoRA download request failed:', e)
        return
      }
      // Poll every 2s until the file appears (up to ~3 min)
      for (let i = 0; i < 90; i++) {
        await new Promise(r => setTimeout(r, 2000))
        const refreshed = await api.fetchLoras(modelType)
        if (refreshed.loras.find(matchesEditAnything)) {
          console.log(`[EditAnything] LoRA ready: ${EDIT_ANYTHING_FILENAME}`)
          try { await get().loadLoras(modelType) } catch { /* non-fatal */ }
          return
        }
      }
      console.warn('[EditAnything] LoRA download did not complete in time')
    } catch (e) {
      console.error('[EditAnything] ensureEditAnythingLora failed:', e)
    }
  },

  setLoraWeight: (filename, phaseIndex, value) => {
    const { params, loraWeights, modelOptions, generationMode, editSubMode } = get()
    const newWeights = { ...loraWeights }
    if (!newWeights[filename]) return
    const recastSinglePhase = generationMode === 'avatar' && editSubMode === 'recast'
    const phases = recastSinglePhase ? 1 : Math.max(1, modelOptions?.guidance_max_phases ?? 1)
    if (phaseIndex < 0 || phaseIndex >= phases) return
    const currentWeights = newWeights[filename]
    newWeights[filename] = Array.from(
      { length: phases },
      (_, i) => currentWeights[i] ?? currentWeights[currentWeights.length - 1] ?? 1.0,
    )
    newWeights[filename][phaseIndex] = value

    // Reserialize
    const multipliers = params.activated_loras.map(name => {
      const w = newWeights[name] || [1.0]
      return Array.from(
        { length: phases },
        (_, i) => w[i] ?? w[w.length - 1] ?? 1.0,
      ).map(v => v.toFixed(2)).join(';')
    }).join(' ')

    set(s => ({
      loraWeights: newWeights,
      params: { ...s.params, loras_multipliers: multipliers },
    }))
    rememberNativeLoras(get())
    // Persist LoRA state
    const s = get()
    const mode = s.generationMode
    const updatedLoraPerMode = {
      ...s.savedLoraPerMode,
      [mode]: { activated_loras: s.params.activated_loras, loras_multipliers: multipliers, loraWeights: newWeights, availableLoras: s.availableLoras },
    }
    set({ savedLoraPerMode: updatedLoraPerMode })
    _saveSettings({ generationMode: mode, selectedModelPerMode: s.selectedModelPerMode, savedParamsPerMode: s.savedParamsPerMode, savedLoraPerMode: updatedLoraPerMode, savedPromptPerMode: s.savedPromptPerMode }, s.loraIdByFilename)
  },

  // Presets
  presets: [],
  presetsLoading: false,

  loadPresets: async () => {
    set({ presetsLoading: true })
    try {
      const { presets } = await api.fetchPresets()
      set({ presets })
    } catch (e) {
      console.error('Failed to load presets:', e)
    } finally {
      set({ presetsLoading: false })
    }
  },

  savePreset: async (name) => {
    const { params, loraWeights, generationMode, modelOptions } = get()
    try {
      const preset = await api.createPreset({
        name,
        mode: generationMode,
        model_type: params.model_type,
        prompt: '',
        activated_loras: params.activated_loras,
        loras_multipliers: params.loras_multipliers,
        lora_weights: loraWeights,
        params: {
          num_inference_steps: params.num_inference_steps,
          guidance_scale: params.guidance_scale,
          resolution: params.resolution,
          seed: params.seed,
          negative_prompt: params.negative_prompt,
          flow_shift: params.flow_shift,
          self_refiner_setting: params.self_refiner_setting,
          ...(modelOptions?.model_type === params.model_type
            && modelOptions.minimax_h3_fused_turbo
            ? { sample_solver: params.sample_solver }
            : {}),
          stage2_steps: params.stage2_steps,
          ...(isKreaIdentityEdit(params.model_type)
            ? { custom_settings: { ...normalizeKreaIdentitySettings(params.custom_settings, hasKreaPlacement(params.model_type)) } }
            : {}),
        },
      })
      set(s => ({ presets: [...s.presets, preset] }))
    } catch (e) {
      console.error('Failed to save preset:', e)
    }
  },

  loadPreset: (preset) => {
    const state = get()
    if (state.generationMode === 'image' && preset.model_type !== state.params.model_type
        && state.models.some(model => model.model_type === preset.model_type)
        && (isNativeKreaEdit(preset.model_type) || isNativeKreaEdit(state.params.model_type))) {
      state.selectModel(preset.model_type, state.params)
    }
    const newParams: Partial<GenerateParams> & { sample_solver?: string } = {
      activated_loras: preset.activated_loras,
      loras_multipliers: preset.loras_multipliers,
      ...(preset.params as Partial<GenerateParams>),
    }
    if (hasKreaPlacement(preset.model_type)) {
      newParams.custom_settings = { ...newParams.custom_settings, ...normalizeKreaIdentitySettings(preset.params?.custom_settings, true) }
    }
    if (
      state.modelOptions?.model_type === state.params.model_type
      && state.modelOptions.minimax_h3_fused_turbo
      && state.params.model_type === preset.model_type
    ) {
      const refinerSetting = Number(newParams.self_refiner_setting ?? 0)
      newParams.self_refiner_setting = refinerSetting
      newParams.sample_solver = refinerSetting > 0
        ? 'euler'
        : (state.modelOptions.minimax_h3_sampler || 'res_multistep')
    }
    set(s => ({
      params: { ...s.params, ...newParams },
      loraWeights: preset.lora_weights || {},
    }))
    rememberNativeLoras(get())
    _rememberInferenceSteps(get, set, get().params.model_type, newParams.num_inference_steps)
    if (newParams.custom_settings) _rememberKreaIdentitySettings(get, set, get().params.model_type, newParams.custom_settings)
  },

  deletePreset: async (id) => {
    try {
      await api.deletePreset(id)
      set(s => ({ presets: s.presets.filter(p => p.id !== id) }))
    } catch (e) {
      console.error('Failed to delete preset:', e)
    }
  },

  // Model options
  modelOptions: null,
  modelOptionsLoading: false,

  loadModelOptions: async (modelType, preserveEditsSince) => {
    const seq = ++_modelOptionsSeq
    set({ modelOptionsLoading: true })
    try {
      const fetchedOptions = await api.fetchModelOptions(modelType)
      const options = isPikaFlexModelType(modelType, fetchedOptions)
        ? { ...fetchedOptions, minimax_h3_turbo: undefined }
        : fetchedOptions
      // Staleness guard: a newer loadModelOptions call was issued while this
      // fetch was in flight (rapid model switching, or a settings restore
      // that jumped models). Applying a superseded response would clobber
      // params (default steps/guidance) and modelOptions with the WRONG
      // model's values — last requested wins.
      if (seq !== _modelOptionsSeq) return
      const activeState = get()
      const sameH3FramesRefresh = activeState.modelOptions?.model_type === modelType
        && activeState.params.model_type === modelType
        && activeState.studioVideoWorkflow === 'frames'
        && String(activeState.modelOptions?.architecture || '').startsWith('minimax_h3')
        && activeState.modelOptions?.omni_reference !== true
        && String(options.architecture || '').startsWith('minimax_h3')
        && options.omni_reference !== true
      const { durationSeconds, slidingWindowSeconds } = activeState
      const sameModelOptions = activeState.modelOptions?.model_type === modelType
      const fps = options.fps || 16
      // Set overlap from model defaults
      const swDefaults = (options as unknown as Record<string, unknown>).sliding_window_defaults as Record<string, number> | undefined
      const overlapDefault = sameH3FramesRefresh
        ? _normalizeSlidingWindowOverlap(activeState.slidingWindowOverlap, swDefaults)
        : swDefaults?.overlap_default ?? 5
      const storedDiscard = Number(activeState.params.sliding_window_discard_last_frames)
      const discardDefault = sameH3FramesRefresh && Number.isFinite(storedDiscard)
        ? Math.max(0, storedDiscard)
        : swDefaults?.discard_last_frames ?? 0
      const minimumDuration = Math.max(1, (options.frames_minimum || fps) / fps)
      const extendedDuration = activeState.params.minimax_h3_extended_duration === true
        && supportsH3ExtendedDuration(options)
      const effectiveMaximumFrames = h3MaximumFrames(options, extendedDuration)
      const nativeMaximumDuration = effectiveMaximumFrames
        ? effectiveMaximumFrames / fps
        : null
      const h3ReferenceSequence = (
        options.omni_reference === true
        && activeState.params.minimax_h3_reference_sequence === true
      )
      const isH3 = !options.audio_only && String(options.architecture || '').startsWith('minimax_h3')
      const maximumDuration = options.omni_reference === true
        ? (nativeMaximumDuration && !h3ReferenceSequence
            ? nativeMaximumDuration
            : Number.POSITIVE_INFINITY)
        : (!options.sliding_window && nativeMaximumDuration
            ? nativeMaximumDuration
            : Number.POSITIVE_INFINITY)
      let nextDurationSeconds = sameH3FramesRefresh
        ? durationSeconds
        : Math.min(
            maximumDuration,
            Math.max(minimumDuration, durationSeconds),
          )
      if (
        !sameH3FramesRefresh
        &&
        options.sliding_window
        && nativeMaximumDuration
        && nextDurationSeconds <= Math.round(nativeMaximumDuration * 10) / 10
      ) {
        // H3's native ceiling is 14.375s but the UI displays one decimal.
        // Treat displayed 14.4s as that same one-window endpoint instead of
        // scheduling a second minimum-size pass for one rounded frame.
        nextDurationSeconds = Math.min(
          nextDurationSeconds,
          nativeMaximumDuration,
        )
      }
      let nextWindowFrames = Math.round(slidingWindowSeconds * fps)
      if (options.sliding_window && swDefaults?.window_default != null && !sameH3FramesRefresh) {
        nextWindowFrames = swDefaults.window_default
      }
      if (options.sliding_window && swDefaults) {
        nextWindowFrames = Math.max(
          swDefaults.window_min ?? 1,
          Math.min(swDefaults.window_max ?? nextWindowFrames, nextWindowFrames),
        )
      } else if (!options.sliding_window) {
        nextWindowFrames = h3ReferenceSequence && options.frames_maximum
          ? options.frames_maximum
          : Math.round(nextDurationSeconds * fps)
      }
      let nextWindowSeconds = nextWindowFrames / fps
      let nextWindowLocked = false
      const paramUpdates: Record<string, unknown> = {
        video_length: Math.round(nextDurationSeconds * fps),
        sliding_window_size: nextWindowFrames,
        sliding_window_overlap: overlapDefault,
        sliding_window_discard_last_frames: discardDefault,
      }
      if (!sameModelOptions || activeState.params.guidance_phases == null) {
        const resolvedPhases = Number(options.default_guidance_phases)
        const selectedPhases = Number.isFinite(resolvedPhases) && resolvedPhases > 0
          ? Math.round(resolvedPhases) : 1
        paramUpdates.guidance_phases = Math.max(
          1,
          Math.min(options.guidance_max_phases || selectedPhases, selectedPhases),
        )
      }
      if (!sameModelOptions || activeState.params.guidance2_scale == null) {
        paramUpdates.guidance2_scale = typeof options.default_guidance2_scale === 'number'
          && Number.isFinite(options.default_guidance2_scale)
          ? options.default_guidance2_scale : undefined
      }
      if (!sameModelOptions || activeState.params.switch_threshold == null) {
        paramUpdates.switch_threshold = typeof options.default_switch_threshold === 'number'
          && Number.isFinite(options.default_switch_threshold)
          ? options.default_switch_threshold : undefined
      }
      let nextResolutionPreset = activeState.resolutionPreset
      let nextAspectRatio = activeState.aspectRatio
      const modelPresetOrder = options.resolution_preset_order || []
      if (['1k', '2k', '4k'].includes(nextResolutionPreset) && !modelPresetOrder.includes(nextResolutionPreset)) {
        nextResolutionPreset = '720p'
        paramUpdates.resolution = resolveResolution(options, nextResolutionPreset, nextAspectRatio)
      }
      if (modelPresetOrder.length > 0) {
        if (!modelPresetOrder.includes(nextResolutionPreset)) {
          // A model-specific list can contain an expensive experimental tier
          // at the end. Select its ordinary 720p tier when the previous
          // model's preset is unavailable instead of silently jumping to the
          // largest canvas.
          nextResolutionPreset = options.default_resolution_preset
            ?? (modelPresetOrder.includes('720p') ? '720p' : modelPresetOrder[0])
        }
        if (nextAspectRatio === 'auto' && !options.supports_auto_aspect) {
          nextAspectRatio = '16:9'
        }
        const selectedPresetValues = options.resolution_presets?.[nextResolutionPreset]?.values
        if ((options.fixed_resolution_presets || nextAspectRatio === '21:9')
          && !selectedPresetValues?.[nextAspectRatio]) {
          nextAspectRatio = '16:9'
        }
        paramUpdates.resolution = resolveResolution(
          options,
          nextResolutionPreset,
          nextAspectRatio,
        )
      } else if (
        nextAspectRatio === 'auto'
        && activeState.generationMode !== 'image'
        && !options.supports_auto_aspect
      ) {
        nextAspectRatio = '16:9'
        paramUpdates.resolution = resolveResolution(
          options,
          nextResolutionPreset,
          nextAspectRatio,
        )
      }
      if (isPikaFlexSinglePass(options)) {
        const minimumFrames = options.frames_minimum ?? 124
        const maximumFrames = effectiveMaximumFrames ?? options.frames_maximum ?? 362
        const step = options.frames_steps ?? 17
        const frames = normalizeH3ClipFrames(
          Math.round(nextDurationSeconds * fps),
          minimumFrames,
          maximumFrames,
          step,
        )
        nextDurationSeconds = frames / fps
        nextWindowFrames = frames
        nextWindowSeconds = nextDurationSeconds
        nextWindowLocked = false
        Object.assign(paramUpdates, {
          video_length: frames,
          sliding_window_size: frames,
          sliding_window_overlap: 0,
          sliding_window_discard_last_frames: 0,
          sliding_window_memory_override: false,
          minimax_h3_extended_duration: false,
          minimax_h3_multi_window: false,
          minimax_h3_reference_sequence: false,
          minimax_h3_sequence_clip_frames: undefined,
          minimax_h3_sequence_memory_override: false,
        })
      } else if (isH3) {
        const selectedResolution = String(
          paramUpdates.resolution || activeState.params.resolution || '',
        )
        const overrideKey = h3WindowOverrideKey(modelType, selectedResolution)
        const savedOverride = activeState.h3WindowOverrides[overrideKey]
        const memoryPolicy = options.omni_reference === true
          ? options.omni_sequence_memory_policy
          : options.sliding_window_memory_policy
        const recommendation = options.omni_reference === true
          ? recommendedH3OmniSequenceProfile(
              memoryPolicy,
              selectedResolution,
              activeState.systemStats?.gpu.vram_total_gb ?? 0,
              options.frames_minimum ?? 124,
              options.frames_maximum ?? 345,
              options.frames_steps ?? 17,
              activeState.systemStats?.ram?.total_gb ?? 0,
            )
          : recommendedH3PassProfile(
              memoryPolicy,
              selectedResolution,
              activeState.systemStats?.gpu.vram_total_gb ?? 0,
              activeState.systemStats?.ram?.total_gb ?? 0,
            )
        const selectedFrames = (sameH3FramesRefresh && activeState.slidingWindowLocked) || extendedDuration
          ? Math.round(slidingWindowSeconds * fps) : savedOverride ?? recommendation?.frames
        if (selectedFrames != null) {
          nextWindowFrames = normalizeH3NativeFrames(
            selectedFrames,
            options.frames_minimum ?? 124,
            effectiveMaximumFrames ?? 345,
            options.frames_steps ?? 17,
          )
          nextWindowSeconds = nextWindowFrames / fps
          paramUpdates.sliding_window_size = nextWindowFrames
        }
        nextWindowLocked = sameH3FramesRefresh
          ? activeState.slidingWindowLocked
          : extendedDuration || savedOverride != null
        paramUpdates.sliding_window_memory_override = nextWindowLocked
        if (options.omni_reference === true) {
          paramUpdates.minimax_h3_sequence_memory_override = nextWindowLocked
          if (h3ReferenceSequence) {
            paramUpdates.minimax_h3_sequence_clip_frames = nextWindowFrames
          }
        }
        const multiWindowEnabled = options.omni_reference === true
          ? h3ReferenceSequence
          : activeState.params.minimax_h3_multi_window === true
        if (!multiWindowEnabled && !sameH3FramesRefresh) {
          nextDurationSeconds = Math.min(nextDurationSeconds, nextWindowSeconds)
          paramUpdates.video_length = Math.round(nextDurationSeconds * fps)
        }
      }
      // Apply model defaults for inference steps and guidance scale
      if (options.default_num_inference_steps != null) {
        paramUpdates.num_inference_steps = activeState.params.minimax_h3_turbo_mode === false
          && options.minimax_h3_turbo?.default_enabled
          ? options.minimax_h3_turbo.unaccelerated_steps ?? options.default_num_inference_steps
          : options.default_num_inference_steps
      }
      const rememberedSteps = _rememberedModelSteps(activeState, modelType, options)
      if (rememberedSteps != null) paramUpdates.num_inference_steps = rememberedSteps
      const modelCustomSettings = _kreaCustomSettingsForModel(activeState.params.custom_settings, modelType, activeState.kreaIdentitySettingsPerModel)
      if (!options.minimax_h3_reference_compression && modelCustomSettings) {
        delete modelCustomSettings.h3_reference_compression
      }
      paramUpdates.custom_settings = modelCustomSettings
      if (options.default_guidance_scale != null) {
        paramUpdates.guidance_scale = options.default_guidance_scale
      }
      if (options.minimax_h3_text_encoder_choices?.length) {
        const currentEncoder = get().params.minimax_h3_text_encoder
        const valid = options.minimax_h3_text_encoder_choices.some(
          choice => choice.value === currentEncoder
        )
        if (!valid) {
          paramUpdates.minimax_h3_text_encoder = (
            options.minimax_h3_text_encoder_default
            || options.minimax_h3_text_encoder_choices[0].value
          )
        }
      }
      if (options.minimax_h3_video_vae_choices?.length && !options.minimax_h3_video_vae_choices.some(choice => choice.value === get().params.minimax_h3_video_vae)) {
        paramUpdates.minimax_h3_video_vae = 'auto'
      }
      if (options.ltx25_video_vae_choices?.length) {
        const currentVideoVae = get().params.ltx25_video_vae
        const valid = options.ltx25_video_vae_choices.some(
          choice => choice.value === currentVideoVae
        )
        if (!valid) {
          paramUpdates.ltx25_video_vae = (
            options.ltx25_video_vae_default
            || options.ltx25_video_vae_choices[0].value
          )
        }
      }
      const requestedAttention = get().params.override_attention
      // Fused's SLA/default-off SDPA choices must not opt a different
      // Full/Pruned checkpoint into sparse attention or force slower SDPA.
      // Restored output params are applied after options and still win.
      const inheritedFusedAttention = (
        requestedAttention === 'sla' || requestedAttention === 'sdpa' || requestedAttention === 'veda'
      )
        && activeState.modelOptions?.minimax_h3_fused_turbo === true
        && activeState.modelOptions.model_type !== modelType
        && options.sla_attention_experimental === true
      paramUpdates.override_attention = normalizeH3Attention(
        options, inheritedFusedAttention ? '' : requestedAttention,
      ) ?? ''
      if (isPikaFlexModelType(modelType, options)) {
        paramUpdates.skip_steps_cache_type = ''
        paramUpdates.skip_steps_multiplier = undefined
        paramUpdates.skip_steps_start_step_perc = undefined
      } else if (
        options.first_block_cache
        && activeState.params.skip_steps_cache_type !== 'first_block'
        && activeState.h3OptimizationPreferences.skip_steps_cache_type === 'first_block'
      ) {
        // Restore the durable preference when switching back to a checkpoint
        // that supports First Block Cache after a Pika model cleared runtime state.
        paramUpdates.skip_steps_cache_type = 'first_block'
        paramUpdates.skip_steps_multiplier = activeState.h3OptimizationPreferences.skip_steps_multiplier
          ?? options.default_skip_steps_multiplier ?? 0.08
        paramUpdates.skip_steps_start_step_perc = activeState.h3OptimizationPreferences.skip_steps_start_step_perc
          ?? options.default_skip_steps_start_step_perc ?? 25
      }
      if (options.minimax_h3_fused_turbo) {
        // This checkpoint's acceleration adapters are already fused into
        // its transformer. Never inherit an independent cache recipe across
        // a model switch.
        paramUpdates.skip_steps_cache_type = ''
      }
      if (options.minimax_h3_baked_turbo) {
        const requestedAttention = get().params.override_attention
        paramUpdates.override_attention = requestedAttention === 'sdpa'
          ? 'sdpa'
          : requestedAttention === 'sol' && options.sol_attention
            && options.sol_attention_status?.supported ? 'sol' : ''
        paramUpdates.skip_steps_cache_type = ''
        paramUpdates.custom_settings = { ...modelCustomSettings, audio_refinement: 'none' }
      }
      if (options.minimax_h3_turbo) {
        // Undefined means a fresh model selection; an explicit false is a
        // user opt-out (including restored settings) and must remain off.
        const turboEnabled = get().params.minimax_h3_turbo_mode
          ?? (activeState.params.model_type === modelType
            && options.minimax_h3_turbo.default_enabled === true)
        paramUpdates.minimax_h3_turbo_mode = turboEnabled
        const turboPresets = options.minimax_h3_turbo.presets?.length
          ? options.minimax_h3_turbo.presets
          : [{
              id: options.minimax_h3_turbo.preset_id,
              filename: options.minimax_h3_turbo.filename,
              steps: options.minimax_h3_turbo.steps,
            }]
        const requestedPresetId = get().params.minimax_h3_turbo_preset
        const selectedPreset = (
          turboPresets.find(preset => preset.id === requestedPresetId)
          || turboPresets.find(preset => preset.id === options.minimax_h3_turbo?.preset_id)
          || turboPresets[0]
        )
        paramUpdates.minimax_h3_turbo_preset = selectedPreset.id
        // A restored Turbo preset always displays the same step count the
        // backend will enforce. This also closes a race where model defaults
        // (20 steps) arrive after the user checks Turbo (currently 8-step PDD).
        if (turboEnabled) {
          paramUpdates.num_inference_steps = selectedPreset.steps
          const selectedRecipe = options.minimax_h3_turbo.presets?.find(preset => preset.id === selectedPreset.id)
          if (selectedRecipe?.generation_settings?.guidance_scale != null) {
            paramUpdates.guidance_scale = selectedRecipe.generation_settings.guidance_scale
          }
        }
      } else {
        // Model switches preserve most Studio params. Never carry the Full-H3
        // Turbo flag invisibly into a Pruned H3 or unrelated model.
        paramUpdates.minimax_h3_turbo_mode = false
        paramUpdates.minimax_h3_turbo_preset = undefined
      }
      // TTS default duration. Prefer the model's declared `default` (DramaBox
      // uses 0 = auto-derive from prompt); fall back to `max` (legacy behavior
      // for older TTS models that didn't declare a default), then 600.
      const ttsDefaults: Record<string, unknown> = {}
      if (options.audio_only && options.duration_slider) {
        const ds = options.duration_slider
        ttsDefaults.durationSeconds = options.speech_auto_duration
          ? (() => {
              const requested = typeof activeState.params.duration_seconds === 'number'
                ? activeState.params.duration_seconds : ds.default
              return requested === 0 && options.speech_auto_duration
                ? 0 : Math.max(1, Math.min(ds.max, requested || ds.default || 60))
            })()
          : (options.audio_segment_max_seconds || isFishSpeechArchitecture(options.architecture))
          && activeState.modelOptions?.architecture === options.architecture
          ? Math.max(ds.min, Math.min(ds.max, durationSeconds))
          : ds.default ?? ds.max ?? 600
      }
      // Clamp current voice count to the new model's max_voice_count (e.g.
      // user had 5 voices on Kugel, switches to Scenema which caps at 2 —
      // trim slots 3-5 so the UI doesn't show ghost voices that the backend
      // would silently ignore).
      const newMaxVoiceCount = options.audio_only ? ttsVoiceLimit(options) : 6
      const currentVoiceCount = get().ttsVoiceCount
      if (options.audio_only && get().audioSubMode === 'speech') {
        const trimmedVoices = get().ttsVoices.slice(0, newMaxVoiceCount)
        const nextVoiceCount = Math.min(currentVoiceCount, newMaxVoiceCount)
        ttsDefaults.ttsVoiceCount = nextVoiceCount
        ttsDefaults.ttsVoices = trimmedVoices
        ttsDefaults.ttsSpeakerName1 = trimmedVoices[0]?.name || ''
        ttsDefaults.ttsSpeakerName2 = trimmedVoices[1]?.name || ''
        ttsDefaults.audioGuideFilename = trimmedVoices[0]?.filename || null
        ttsDefaults.audioGuide2Filename = trimmedVoices[1]?.filename || null
        // Re-derive audio_prompt_type from the clamped count using the new
        // model's selection list.
        paramUpdates.audio_prompt_type = newMaxVoiceCount
          ? ttsAudioModeForCount(nextVoiceCount, options, String(get().params.audio_prompt_type || ''))
          : ''
        Object.assign(paramUpdates, ttsVoicePaths(trimmedVoices, nextVoiceCount))
      }
      if (preserveEditsSince) {
        for (const field of [..._PRIMARY_MODEL_DEFAULT_FIELDS, 'custom_settings']) {
          if (!Object.is(
            (activeState.params as unknown as Record<string, unknown>)[field],
            (preserveEditsSince as unknown as Record<string, unknown>)[field],
          )) delete (paramUpdates as Record<string, unknown>)[field]
        }
      }
      set(s => ({
        ...ttsDefaults,
        modelOptions: options,
        modelOptionsLoading: false,
        ...(!activeState.modelsLoading && activeState.modelsLoaded && !_modelCatalogReadFailed
          && _startupDefaultsPending?.modelType !== modelType ? {modelsLoadError: null} : {}),
        durationSeconds: (
          typeof ttsDefaults.durationSeconds === 'number'
            ? ttsDefaults.durationSeconds
            : nextDurationSeconds
        ),
        slidingWindowSeconds: nextWindowSeconds,
        slidingWindowOverlap: overlapDefault,
        slidingWindowLocked: nextWindowLocked,
        resolutionPreset: nextResolutionPreset,
        aspectRatio: nextAspectRatio,
        params: {
          ...s.params,
          ...paramUpdates,
        },
      }))
      if (
        options.minimax_h3_turbo?.default_enabled
        && activeState.params.model_type === modelType
        && activeState.params.minimax_h3_turbo_mode == null
      ) {
        const preset = options.minimax_h3_turbo.presets.find(
          item => item.id === paramUpdates.minimax_h3_turbo_preset,
        )
        if (preset) {
          // Use the same visible LoRA/weight state as the Turbo checkbox.
          if (!get().params.activated_loras.includes(preset.filename)) {
            get().toggleLora(preset.filename)
          }
          get().setLoraWeight(preset.filename, 0, preset.weight)
          get().setParam('minimax_h3_turbo_preset', preset.id)
          get().setParam('minimax_h3_turbo_mode', true)
        }
      }
    } catch {
      // Same staleness rule as the success path — a superseded request's
      // failure must not null out the newer request's options.
      if (seq === _modelOptionsSeq) {
        set({ modelOptions: null, modelOptionsLoading: false })
      }
    }
  },

  // System config
  systemConfig: null,
  systemConfigLoading: false,
  loadSystemConfig: async () => {
    set({ systemConfigLoading: true })
    try {
      const config = await api.fetchSystemConfig()
      set({ systemConfig: config, systemConfigLoading: false })
    } catch (e) {
      console.error('Failed to load system config:', e)
      set({ systemConfigLoading: false })
    }
  },
  updateSystemConfig: async (partial) => {
    try {
      const result = await api.updateSystemConfig(partial)
      set(s => ({
        systemConfig: s.systemConfig ? {
          ...s.systemConfig, ...partial,
          ...(result.vram_allocator_active !== undefined ? {
            vram_allocator_active: result.vram_allocator_active,
            vram_allocator_restart_required: result.vram_allocator_restart_required,
            vram_allocator_fallback_reason: result.vram_allocator_fallback_reason,
            vram_allocator_cli_override: result.vram_allocator_cli_override,
          } : {}),
          ...(result.ram_allocator_active !== undefined ? {
            ram_allocator_active: result.ram_allocator_active,
            ram_allocator_restart_required: result.ram_allocator_restart_required,
            ram_allocator_fallback_reason: result.ram_allocator_fallback_reason,
            ram_allocator_cli_override: result.ram_allocator_cli_override,
          } : {}),
        } : null,
      }))
      // Changing an auto-managed field switches the backend to manual mode.
      // Refresh its ownership flag so the toggle doesn't misleadingly stay on.
      await get().loadServicesConfig()
    } catch (e) {
      console.error('Failed to update system config:', e)
      get().loadSystemConfig()
    }
  },

  // Hardware detect — see type definition above. Initial value null;
  // populated when AutoPerformanceCard mounts (Settings → System).
  // Refreshed when the user clicks Re-detect on the auto card.
  systemDetect: null,
  loadSystemDetect: async () => {
    try {
      const detect = await api.fetchSystemDetect()
      set({ systemDetect: detect })
    } catch (e) {
      console.error('Failed to load system detect:', e)
    }
  },

  // Live hardware telemetry (HardwareStatusBar). Polled ~2s from the
  // component while mounted. Swallows a single failed tick (e.g. backend
  // restarting) instead of spamming the console at 2s cadence.
  systemStats: null,
  loadSystemStats: async () => {
    try {
      const stats = await api.fetchSystemStats()
      set({ systemStats: stats })
    } catch {
      /* transient poll failure — ignore this tick */
    }
  },

  // Settings tab
  settingsTab: 'performance' as SettingsTab,
  setSettingsTab: (tab) => set({ settingsTab: tab }),

  // Services config
  servicesConfig: null,
  servicesConfigLoading: false,
  loadServicesConfig: async () => {
    set({ servicesConfigLoading: true })
    try {
      const config = await api.fetchServicesConfig()
      set({ servicesConfig: config, servicesConfigLoading: false,
        ...(config.worlds_enabled !== true ? {worldsOpen: false} : {}) })
      if (
        config.nsfw_mode
        && _modelVisibilityHydrated
        && get().models.length > 0
      ) {
        set(s => {
          const next = _enableUninitializedMatureModels(
            s.models,
            s.enabledModels,
          )
          if (!next) return s
          _saveEnabledModels(next)
          return { enabledModels: next }
        })
      }
    } catch (e) {
      console.error('Failed to load services config:', e)
      set({ servicesConfigLoading: false })
    }
  },
  updateServicesConfig: async (partial, options) => {
    try {
      await api.updateServicesConfig(partial)
      // A field awaiting save must see the new masked value before closing.
      const config = await api.fetchServicesConfig()
      set({ servicesConfig: config,
        ...(config.worlds_enabled !== true ? {worldsOpen: false} : {}) })
      // Newly-discovered Mature models appear once when Mature Mode is
      // enabled. Previously initialized models retain the user's whitelist.
      if (partial.nsfw_mode === true && _modelVisibilityHydrated) {
        set(s => {
          const next = _enableUninitializedMatureModels(
            s.models,
            s.enabledModels,
          )
          if (!next) return s
          _saveEnabledModels(next)
          return { enabledModels: next }
        })
      }
    } catch (e) {
      if (options?.throwOnError) throw e
      console.error('Failed to update services config:', e)
      get().loadServicesConfig()
    }
  },

  // LLM state
  llmStatus: null,
  llmLoading: false,
  llmModels: [],
  loadLlmStatus: async () => {
    try {
      const status = await api.fetchLlmStatus()
      set({ llmStatus: status })
    } catch (e) {
      console.error('Failed to load LLM status:', e)
    }
  },
  loadLlmModels: async () => {
    try {
      const data = await api.fetchLlmModels()
      set({ llmModels: data.models })
    } catch (e) {
      console.error('Failed to load LLM models:', e)
    }
  },
  loadLlm: async () => {
    set({ llmLoading: true })
    try {
      const result = await api.loadLlm()
      set({ llmStatus: { loaded: result.loaded, model_id: result.model_id, device: result.device, provider: result.provider || '', mtp_acceleration: result.mtp_acceleration === true }, llmLoading: false })
    } catch (e) {
      console.error('Failed to load LLM:', e)
      set({ llmLoading: false })
    }
  },
  unloadLlm: async () => {
    try {
      await api.unloadLlm()
      set({ llmStatus: { loaded: false, model_id: null, device: null, provider: '' } })
    } catch (e) {
      console.error('Failed to unload LLM:', e)
    }
  },

  // Prompt enhancement
  enhanceOnGeneration: null,
  enhanceOnGenerationDefault: false,
  enhanceOnGenerationRevision: 0,
  setEnhanceOnGeneration: enabled => set(s => ({
    enhanceOnGeneration: enabled, enhanceOnGenerationRevision: s.enhanceOnGenerationRevision + 1,
  })),
  setEnhanceOnGenerationDefault: enabled => {
    _enhancementDefaultChanged = true
    set(s => ({enhanceOnGenerationDefault: enabled, enhanceOnGeneration: null,
      enhanceOnGenerationRevision: s.enhanceOnGenerationRevision + 1}))
    _persistStickyStudioPreferences(get())
  },
  isEnhancing: false,
  promptEnhanceError: null,
  h3WindowPlan: null,
  updateH3WindowPrompt: (index, prompt) => set(s => {
    if (!s.h3WindowPlan || index < 0 || index >= s.h3WindowPlan.windows.length) return {}
    const windows = s.h3WindowPlan.windows.map((window, windowIndex) => (
      windowIndex === index ? { ...window, prompt } : window
    ))
    return {
      h3WindowPlan: {
        ...s.h3WindowPlan,
        // Manual edits may change the entry/exit state used by neighbouring
        // windows. Keep the edited prompts, but don't repair from an old clock.
        camera_checkpoint: null,
        retryable_windows: [],
        windows,
        window_prompts: windows.map(window => window.prompt),
      },
    }
  }),
  clearH3WindowPlan: () => set({ h3WindowPlan: null }),
  enhancePrompt: async (ttsMode?: string, requestedStyle: 'faithful' | 'creative' | 'adaptive' = 'adaptive', retryFlaggedWindows = false) => {
    let state = get()
    const editSession = state.generationMode === 'image' && state.studioImageWorkflow === 'image_edit'
      ? activeImageEditSession(useStudioImageEdit.getState()) : undefined
    const imageEnhancementContext = state.generationMode === 'image' ? {
      prompt: state.params.prompt,
      modelType: String(state.params.model_type || ''),
      generationMode: state.generationMode,
      workflow: state.studioImageWorkflow,
      imageMode: state.params.image_mode,
      imageRefs: state.imageRefs,
      workflowSourcePath: state.imageWorkflowSourcePath,
      imageGuide: state.params.image_guide,
      videoPromptType: state.params.video_prompt_type,
    } : null
    const imageEnhancementContextIsCurrent = () => {
      if (!imageEnhancementContext) return true
      const current = get()
      return current.params.prompt === imageEnhancementContext.prompt
        && String(current.params.model_type || '') === imageEnhancementContext.modelType
        && current.generationMode === imageEnhancementContext.generationMode
        && current.studioImageWorkflow === imageEnhancementContext.workflow
        && current.params.image_mode === imageEnhancementContext.imageMode
        && current.imageRefs === imageEnhancementContext.imageRefs
        && current.imageWorkflowSourcePath === imageEnhancementContext.workflowSourcePath
        && current.params.image_guide === imageEnhancementContext.imageGuide
        && current.params.video_prompt_type === imageEnhancementContext.videoPromptType
        && (imageEnhancementContext.workflow !== 'image_edit'
          || editSession === activeImageEditSession(useStudioImageEdit.getState()))
    }
    const primaryStudioCreate = (
      state.generationMode === 'video'
      && ['frames', 'references', 'avatar'].includes(state.studioVideoWorkflow)
      && Number(state.params.image_mode) === 0
    )
    if (primaryStudioCreate) {
      state.reconcileStudioVideoCreateRoute('Inputs changed')
      state = get()
    }
    if (!state.params.prompt.trim() || state.isEnhancing) return
    const imageEnhancementRequest = imageEnhancementContext
      ? ++_imagePromptEnhancementSequence : null
    const imageEnhancementRequestIsCurrent = () => imageEnhancementRequest === null
      || (imageEnhancementRequest === _imagePromptEnhancementSequence && imageEnhancementContextIsCurrent())
    const finishStaleImageEnhancement = () => {
      if (imageEnhancementRequest !== null && imageEnhancementRequest === _imagePromptEnhancementSequence) {
        set({isEnhancing: false})
      }
    }
    const selectedModelType = String(state.params.model_type || '')
    if (
      selectedModelType
      && state.modelOptions?.model_type !== selectedModelType
      && !sfxModelTypes.has(selectedModelType)
    ) {
      await state.loadModelOptions(selectedModelType)
      state = get()
      if (!imageEnhancementRequestIsCurrent()) return
      if (state.modelOptions?.model_type !== selectedModelType) {
        set({ promptEnhanceError: 'The selected model is still loading. Try Prompt Enhance again in a moment.' })
        return
      }
    }
    const selectedModelDefinition = state.models.find(
      model => model.model_type === state.params.model_type,
    )
    const activeCreateInput = primaryStudioCreate
      ? _studioCreateInputState(state)
      : null
    const activeCreateRoute = primaryStudioCreate
      ? state.studioVideoEffectiveCreateRoute
      : null
    if (
      activeCreateInput
      && !modelSupportsStudioVideoMediaIntent(selectedModelDefinition, activeCreateInput)
    ) {
      set({
        promptEnhanceError: activeCreateInput.conflict
          ? 'Fixed start/end/keyframes cannot be combined with Omni references. Remove one of those input roles to continue.'
          : `No enabled model can use the current ${activeCreateRoute === 'omni' ? 'reference' : activeCreateRoute === 'guided' ? 'frame-guided' : activeCreateRoute === 'audio' ? 'audio-driven' : 'text'} inputs.`,
      })
      return
    }
    const { generationMode, startImage, endImage, imageRefs } = state
    const isH3Writer = String(state.modelOptions?.architecture || selectedModelDefinition?.architecture || '').startsWith('minimax_h3')
    const retryContext = state.h3WindowPlan?.camera_checkpoint?.context as {image_paths?: string[]} | undefined
    if (retryFlaggedWindows && !state.h3WindowPlan?.retryable_windows?.length) {
      set({promptEnhanceError: 'This draft has no saved windows to repair. Create a new draft instead.'})
      return
    }
    const planningStyle = requestedStyle === 'adaptive' && !isH3Writer ? 'faithful' : requestedStyle
    const clearCapturedEnhancement = () => set(s => s.enhanceOnGenerationRevision === state.enhanceOnGenerationRevision
      ? {enhanceOnGeneration: null, enhanceOnGenerationRevision: s.enhanceOnGenerationRevision + 1} : {})
    // Enhancement style belongs to this explicit click, not a future Generate.
    const params = { ...state.params,
      ...(generationMode === 'video' ? {
        minimax_h3_sequence_prompt_mode: planningStyle === 'adaptive' ? 'adaptive' as const : planningStyle === 'creative' ? 'creative' as const : 'auto' as const,
        minimax_h3_window_storyboard: true,
        ltx_window_prompt_mode: planningStyle === 'creative' ? 'creative' as const : 'auto' as const,
      } : {}),
    }
    if (!params.prompt.trim() || state.isEnhancing) return
    let generationWorkInFlight = (
      state.isGenerating
      || state.jobs.some(job => job.status === 'running' || job.status === 'queued')
    )
    if (!generationWorkInFlight) {
      try {
        const active = await api.fetchActiveJobs()
        generationWorkInFlight = active.jobs.some(job => (
          job.status === 'running' || job.status === 'queued'
        ))
      } catch { /* backend guard remains authoritative */ }
    }
    if (!imageEnhancementRequestIsCurrent()) return
    if (generationWorkInFlight) {
      set({
        isEnhancing: false,
        promptEnhanceError: 'A generation is already using or waiting for the GPU. Choose Enhance on generation from the wand menu, then Generate or Add to Queue.',
      })
      return
    }
    set({ isEnhancing: true, promptEnhanceError: null })
    try {
      // Collect images relevant to the CURRENT mode only
      const imagePaths: string[] = []
      let referenceContext: string | undefined
      const isOmniReference = primaryStudioCreate
        ? activeCreateRoute === 'omni'
        : Boolean(
            state.modelOptions?.omni_reference === true
            || _isOmniVideoModel(selectedModelDefinition)
          )
      const useStudioFrameInputs = !primaryStudioCreate || activeCreateRoute === 'guided' || activeCreateRoute === 'avatar'
      const isH3FirstLast = (
        String(
          state.modelOptions?.architecture
          || selectedModelDefinition?.architecture
          || '',
        ).startsWith('minimax_h3')
        && !isOmniReference
      )
      const isLtxSequence = state.modelOptions?.multi_window_sequence_controls === true
      const injectedPositions = String(params.frames_positions || '').split(/[\s,]+/).filter(Boolean)
      const injectedKeyframes = (
        useStudioFrameInputs
        &&
        isH3FirstLast
        && String(params.video_prompt_type || '').includes('KFI')
        && Array.isArray(params.image_refs)
      ) ? params.image_refs
          .map((path, index) => ({ path, position: injectedPositions[index] || '' }))
          .filter(item => !!item.path && !!item.position)
        : []

      if (isOmniReference) {
        const inventory = _omniEnhanceInventory(params.minimax_h3_references ?? [])
        imagePaths.push(...inventory.imagePaths)
        referenceContext = inventory.referenceContext
      } else if (generationMode === 'image') {
        if (state.studioImageWorkflow === 'image_edit') {
          const source = editSession?.versions.find(asset => asset.id === editSession.sourceId)
          if (!source || !editSession) throw new Error('Choose a source image before enhancing the edit.')
          imagePaths.push(...await Promise.all([source, ...editSession.references].map(imageEditAssetPath)))
          referenceContext = imageEditReferenceNotes(editSession.references)
        }
        if (
          (state.studioImageWorkflow === 'inpaint' || state.studioImageWorkflow === 'outpaint')
          && state.imageWorkflowSourcePath
        ) {
          imagePaths.push(state.imageWorkflowSourcePath)
          referenceContext = state.studioImageWorkflow === 'inpaint'
            ? 'Picture 1 is the source image. Preserve everything outside the supplied edit mask; describe the finished image, not mask instructions.'
            : 'Picture 1 is the protected source image. Extend its scene naturally beyond the existing canvas; describe the complete finished image.'
        } else if (state.studioImageWorkflow === 'generate' && params.image_guide && String(params.video_prompt_type || '').includes('V')) {
          imagePaths.push(String(params.image_guide))
          referenceContext = 'Picture 1 is the source/control image. Preserve the requested structure and change only what the user asks to edit.'
        }
        if (state.studioImageWorkflow === 'generate' || state.modelOptions?.image_ref_inpaint) {
          for (const ref of imageRefs) {
            try {
              const uploaded = await api.uploadImage(ref)
              imagePaths.push(uploaded.path)
            } catch { /* best effort */ }
          }
        }
      } else {
        // Video/Avatar mode normally sends the start image. H3 First / Last
        // additionally presents its end and injected frames in the same order
        // the runtime's Qwen conditioner will number them.
        let h3HasStartAttachment = false
        let h3HasEndAttachment = false
        if (useStudioFrameInputs && startImage && !retryFlaggedWindows) {
          try {
            const uploaded = await api.uploadImage(startImage)
            imagePaths.push(uploaded.path)
            h3HasStartAttachment = true
          } catch { /* best effort */ }
        } else if (useStudioFrameInputs && params.image_start && typeof params.image_start === 'string') {
          imagePaths.push(params.image_start as string)
          h3HasStartAttachment = true
        }
        if (isH3FirstLast) {
          if (useStudioFrameInputs && endImage && !retryFlaggedWindows) {
            try {
              const uploaded = await api.uploadImage(endImage)
              imagePaths.push(uploaded.path)
              h3HasEndAttachment = true
            } catch { /* best effort */ }
          } else if (useStudioFrameInputs && params.image_end && typeof params.image_end === 'string') {
            imagePaths.push(params.image_end)
            h3HasEndAttachment = true
          }
          for (const keyframe of useStudioFrameInputs ? injectedKeyframes : []) {
            // Reusing the same file at two positions still creates two Qwen
            // picture slots, so preserve duplicates and their ordering.
            imagePaths.push(keyframe.path)
          }

          let pictureIndex = 0
          const alignmentLines: string[] = []
          const h3Fps = state.modelOptions?.fps ?? 24
          const h3Duration = Number(params.video_length || 0) / h3Fps
          if (h3HasStartAttachment) {
            alignmentLines.push(`For the target video, at 0.00 seconds into the target video, <Picture ${++pictureIndex}> (from [Shot 1]) is fully referenced.`)
          }
          if (h3HasEndAttachment) {
            alignmentLines.push(`At ${h3Duration.toFixed(2)} seconds, <Picture ${++pictureIndex}> is the required final-frame destination.`)
          }
          for (const keyframe of injectedKeyframes) {
            const match = /^W1:(\d{1,3})$/i.exec(keyframe.position)
            let localSeconds: number | null = null
            if (match) localSeconds = h3Duration * Math.min(100, Number(match[1])) / 100
            else if (/^\d+$/.test(keyframe.position)) localSeconds = Math.max(0, Number(keyframe.position) - 1) / h3Fps
            else if (/^l$/i.test(keyframe.position)) localSeconds = h3Duration
            const timing = localSeconds == null
              ? `at timeline position ${keyframe.position}`
              : `at ${localSeconds.toFixed(2)} seconds into the target video`
            alignmentLines.push(`${timing}, <Picture ${++pictureIndex}> is fully referenced as an exact injected frame; reach it naturally and continue from it.`)
          }
          referenceContext = alignmentLines.join('\n') || undefined
        }
      }
      // Include duration/window info for video models
      const fps = state.modelOptions?.fps ?? 16
      const swDefaults = (state.modelOptions as Record<string, unknown> | null)?.sliding_window_defaults as Record<string, number> | undefined
      const windowDefaults = params.minimax_h3_extended_duration === true
        && supportsH3ExtendedDuration(state.modelOptions)
        ? { ...swDefaults, window_max: h3MaximumFrames(state.modelOptions, true) ?? swDefaults?.window_max }
        : swDefaults
      const h3FramesStoryboard = (
        state.studioVideoWorkflow === 'frames'
        && isH3FirstLast
        && params.minimax_h3_multi_window === true
      )
      const windowFrames = normalizeSlidingWindowFrames(
        Math.round(state.slidingWindowSeconds * fps),
        windowDefaults,
      )
      const overlapFrames = _normalizeSlidingWindowOverlap(
        state.slidingWindowOverlap,
        swDefaults,
      )
      const discardFrames = h3FramesStoryboard
        ? resolveH3StoryboardDiscardFrames(swDefaults, params.custom_settings)
        : swDefaults?.discard_last_frames ?? 0
      const windowSeconds = windowFrames / fps
      const overlapSec = overlapFrames / fps
      const discardSec = discardFrames / fps
      const supportsSlidingWindows = state.modelOptions?.sliding_window === true
      const firstWindowSeconds = (
        state.studioVideoWorkflow === 'extend'
        && supportsSlidingWindows
      )
        ? continuationFirstWindowFrames(
            windowFrames,
            overlapFrames,
          ) / fps
        : windowSeconds
      const plannedDuration = durationWindowPlan(
        state.durationSeconds,
        windowSeconds,
        overlapSec,
        discardSec,
        firstWindowSeconds,
      )
      const windowCount = supportsSlidingWindows
        && (!isH3FirstLast || params.minimax_h3_multi_window === true)
        && (!isLtxSequence || params.ltx_multi_window === true)
        ? plannedDuration.windowCount
        : 1
      const totalFrames = Math.max(1, Math.round(state.durationSeconds * fps))
      const h3NativeMaximumFrames = h3MaximumFrames(state.modelOptions, params.minimax_h3_extended_duration)
      const h3SequenceBudget = (
        isOmniReference
        && params.minimax_h3_reference_sequence === true
        && h3NativeMaximumFrames != null
      ) ? effectiveH3OmniSequenceFrames({
          policy: state.modelOptions?.omni_sequence_memory_policy,
          resolution: String(params.resolution || ''),
          totalVramGb: state.systemStats?.gpu.vram_total_gb ?? 0,
          totalRamGb: state.systemStats?.ram?.total_gb ?? 0,
          minimumFrames: state.modelOptions?.frames_minimum ?? 124,
          maximumFrames: h3NativeMaximumFrames,
          frameStep: state.modelOptions?.frames_steps ?? 17,
          selectedFrames: Math.round(state.slidingWindowSeconds * fps),
          manualOverride: state.slidingWindowLocked,
        }) : null
      const h3SequenceClipFrames = h3SequenceBudget?.frames
        ?? h3NativeMaximumFrames
      const shouldPlanH3Sequence = (
        generationMode === 'video'
        && isOmniReference
        && params.minimax_h3_reference_sequence === true
        && params.minimax_h3_sequence_prompt_mode !== 'manual'
        && h3SequenceClipFrames != null
        && totalFrames > h3SequenceClipFrames
      )
      const h3PlanningSource = (
        typeof params._h3_original_prompt === 'string'
        && params._h3_original_prompt.trim()
      ) || params.prompt

      if (shouldPlanH3Sequence) {
        const plan = await api.planH3Sequence({
          ...(retryFlaggedWindows && state.h3WindowPlan ? { retry_plan: state.h3WindowPlan } : {}),
          prompt: h3PlanningSource,
          model_type: params.model_type,
          resolution: params.resolution,
          total_frames: totalFrames,
          references: params.minimax_h3_references ?? [],
          activated_loras: params.activated_loras.length > 0 ? params.activated_loras : undefined,
          sequence_clip_frames: h3SequenceClipFrames,
          sequence_memory_override: state.slidingWindowLocked,
          minimax_h3_extended_duration: params.minimax_h3_extended_duration,
          overlap_frames: state.slidingWindowOverlap,
          sequence_continuity: params.minimax_h3_sequence_continuity !== false,
          ..._sourceAudioTranscriptRequestParams(state),
          camera_coverage: params.minimax_h3_camera_coverage || 'auto',
          planning_style: planningStyle,
        })
        const effectiveClipFrames = plan.effective_window_frames
          || plan.window_frames
        set(s => ({
          h3WindowPlan: plan,
          slidingWindowSeconds: effectiveClipFrames / fps,
          params: {
            ...s.params,
            prompt: plan.source_prompt || h3PlanningSource,
            _h3_original_prompt: undefined,
            _prompt_enhancement: plan.draft_history_id ? {
              version: 1,
              state: 'review',
              original_prompt: h3PlanningSource,
              enhanced_prompt: plan.window_prompts?.join('\n') || plan.source_prompt,
              draft_history_id: plan.draft_history_id,
            } : undefined,
            minimax_h3_sequence_clip_frames: effectiveClipFrames,
            minimax_h3_sequence_prompt_mode: params.minimax_h3_sequence_prompt_mode,
            minimax_h3_sequence_memory_override: state.slidingWindowLocked,
          },
          isEnhancing: false,
        }))
        clearCapturedEnhancement()
        return
      }

      const shouldPlanH3Windows = (
        generationMode === 'video'
        && state.modelOptions?.sliding_window_auto_prompt_pacing === true
        && params.minimax_h3_multi_window === true
        && params.minimax_h3_window_storyboard !== false
        && params.image_mode !== 2
        && windowCount > 1
      )
      if (shouldPlanH3Windows) {
        // The ordinary H3 enhancer writes one complete Context-IR timeline.
        // Multi-window H3 instead needs a structured storyboard whose prompts
        // contain only their own local actions. Endpoint and injected images
        // were collected above in the runtime's stable presentation order.
        const plan = await api.planH3Windows({
          ...(retryFlaggedWindows && state.h3WindowPlan ? { retry_plan: state.h3WindowPlan } : {}),
          prompt: h3PlanningSource,
          model_type: params.model_type,
          resolution: params.resolution,
          total_frames: totalFrames,
          activated_loras: params.activated_loras.length > 0 ? params.activated_loras : undefined,
          window_frames: windowFrames,
          overlap_frames: overlapFrames,
          discard_frames: discardFrames,
          minimax_h3_multi_window: true,
          custom_settings: params.custom_settings,
          sliding_window_memory_override: state.slidingWindowLocked,
          minimax_h3_extended_duration: params.minimax_h3_extended_duration,
          audio_guide: _sourceAudioTranscriptGuide(state),
          audio_prompt_type: _sourceAudioTranscriptGuide(state)
            ? String(params.audio_prompt_type || '') : undefined,
          ..._sourceAudioTranscriptRequestParams(state),
          has_start_image: !!(startImage || params.image_start),
          has_end_image: !!(endImage || params.image_end),
          image_paths: retryFlaggedWindows ? retryContext?.image_paths : imagePaths.length > 0 ? imagePaths : undefined,
          injected_keyframes: injectedKeyframes.length > 0 ? injectedKeyframes : undefined,
          camera_coverage: params.minimax_h3_camera_coverage || 'auto',
          planning_style: planningStyle,
        })
        const effectiveWindowFrames = plan.effective_window_frames || plan.window_frames
        const effectiveTotalFrames = plan.total_frames || totalFrames
        const effectiveOverlapFrames = plan.overlap_frames ?? overlapFrames
        const effectiveDiscardFrames = plan.discard_frames ?? discardFrames
        set(s => ({
          h3WindowPlan: plan,
          durationSeconds: effectiveTotalFrames / fps,
          slidingWindowSeconds: effectiveWindowFrames / fps,
          slidingWindowOverlap: effectiveOverlapFrames,
          // Clicking Enhance on a multi-window H3 First/Last job is an
          // explicit request to plan the idea across those windows. Turn the
          // planner back on even when an old saved setting left legacy mode
          // disabled; otherwise the ordinary H3 enhancer flattens every
          // window into one globally timed screenplay.
          params: {
            ...s.params,
            prompt: plan.source_prompt || h3PlanningSource,
            _h3_original_prompt: undefined,
            _prompt_enhancement: plan.draft_history_id ? {
              version: 1,
              state: 'review',
              original_prompt: h3PlanningSource,
              enhanced_prompt: plan.window_prompts?.join('\n') || plan.source_prompt,
              draft_history_id: plan.draft_history_id,
            } : undefined,
            video_length: effectiveTotalFrames,
            sliding_window_size: effectiveWindowFrames,
            sliding_window_overlap: effectiveOverlapFrames,
            sliding_window_discard_last_frames: effectiveDiscardFrames,
            minimax_h3_sequence_prompt_mode: params.minimax_h3_sequence_prompt_mode,
            minimax_h3_multi_window: true,
            minimax_h3_window_storyboard: true,
          },
          isEnhancing: false,
        }))
        clearCapturedEnhancement()
        return
      }

      if (retryFlaggedWindows) {
        throw new Error('The window settings changed. Create a new draft for these settings.')
      }
      // Ordinary drafts retain their allowance; the speech writer plans long
      // requests in bounded sections instead of relying on one huge response.
      const maxTokens = (generationMode === 'audio' && ttsMode) ? 2048 : undefined
      const ltxEnhanceSource = (
        generationMode === 'video'
        && isLtxSequence
        && params.ltx_multi_window === true
        && params.ltx_window_prompt_mode !== 'manual'
        && typeof params._ltx_original_prompt === 'string'
        && params._ltx_original_prompt.trim()
      ) ? params._ltx_original_prompt : params.prompt

      if (!imageEnhancementRequestIsCurrent()) {
        finishStaleImageEnhancement()
        return
      }
      const result = await api.llmEnhancePrompt({
        prompt: generationMode === 'audio' && state.audioSubMode === 'speech'
          ? ttsCharacterEnhancePrompt(ltxEnhanceSource, state.ttsVoices,
              ttsSpeakingVoiceCount(state.ttsVoiceCount, state.modelOptions, String(params.audio_prompt_type || '')))
          : ltxEnhanceSource,
        mode: generationMode,
        model_type: params.model_type,
        max_new_tokens: maxTokens,
        resolution: generationMode === 'image' ? params.resolution : undefined,
        image_paths: imagePaths.length > 0 ? imagePaths : undefined,
        duration_seconds: (generationMode === 'video' || generationMode === 'avatar'
          || (generationMode === 'audio' && state.audioSubMode === 'speech'))
          ? state.durationSeconds : undefined,
        window_count: (generationMode === 'video' || generationMode === 'avatar') ? windowCount : undefined,
        window_size_seconds: (generationMode === 'video' || generationMode === 'avatar') ? state.slidingWindowSeconds : undefined,
        window_overlap_seconds: generationMode === 'video' ? overlapSec : undefined,
        window_discard_seconds: generationMode === 'video' ? discardSec : undefined,
        activated_loras: params.activated_loras.length > 0 ? params.activated_loras : undefined,
        tts_enhance_mode: ttsMode || undefined,
        ...(generationMode === 'audio' && state.audioSubMode === 'speech' ? {
          tts_writer_instructions: params._speech_writer_instructions || '',
          tts_target_minutes: params._speech_writer_target_minutes || 0,
        } : {}),
        tts_voice_count: ttsSpeakingVoiceCount(state.ttsVoiceCount, state.modelOptions, String(params.audio_prompt_type || '')) || undefined,
        reference_context: referenceContext,
        // The server derives authoritative Subject/media/voice bindings from
        // these references; the textual inventory remains a compatibility hint.
        minimax_h3_references: isOmniReference ? (params.minimax_h3_references ?? []) : undefined,
        audio_guide: _sourceAudioTranscriptGuide(state),
        audio_prompt_type: _sourceAudioTranscriptGuide(state)
          ? String(params.audio_prompt_type || '') : undefined,
        ..._sourceAudioTranscriptRequestParams(state),
        planning_style: planningStyle,
      })
      if (!imageEnhancementRequestIsCurrent()) {
        finishStaleImageEnhancement()
        return
      }
      const preserveH3Source = (
        generationMode === 'video'
        && state.modelOptions?.architecture?.startsWith('minimax_h3') === true
      )
        ? ((typeof params._h3_original_prompt === 'string'
            && params._h3_original_prompt.trim()) || params.prompt)
        : undefined
      const enhancedLtxLines = result.enhanced
        .replace(/\r\n?/g, '\n')
        .split('\n')
        .map(line => line.trim())
        .filter(Boolean)
      const preserveLtxPlan = (
        generationMode === 'video'
        && isLtxSequence
        && params.ltx_multi_window === true
        && params.ltx_window_prompt_mode !== 'manual'
        && windowCount > 1
        && enhancedLtxLines.length === windowCount
      )
      const ltxSourcePrompt = ltxEnhanceSource
      const preserveLtxSource = generationMode === 'video' && isLtxSequence
      set(s => ({
        params: {
          ...s.params,
          prompt: preserveLtxPlan ? enhancedLtxLines.join('\n') : result.enhanced,
          _prompt_enhancement: {
            version: 1,
            state: 'complete',
            original_prompt: params._prompt_enhancement?.enhanced_prompt === params.prompt
              ? params._prompt_enhancement.original_prompt || params.prompt : params.prompt,
            enhanced_prompt: preserveLtxPlan ? enhancedLtxLines.join('\n') : result.enhanced,
            warnings: result.warnings || [],
            draft_history_id: result.draft_history_id,
          },
          ...(preserveH3Source ? { _h3_original_prompt: preserveH3Source } : {}),
          ...(preserveLtxSource ? { _ltx_original_prompt: ltxSourcePrompt } : {}),
          ...(preserveLtxPlan ? {
            ltx_window_prompts: enhancedLtxLines,
          } : {}),
        },
        promptEnhanceError: result.warnings?.length
          ? `Review this AI draft before generating\n${result.warnings.join('\n')}` : null,
        isEnhancing: false,
      }))
      clearCapturedEnhancement()
      // Auto-parse speaker names from the enhanced text whenever there are
      // voice slots to fill. Previously gated to dialogue mode only; the user
      // expects monologue enhance ("Peter: Hello world.") to also populate
      // voice slot 1 with "Peter". `force=true` overrides the manual flag
      // — enhance creates a fresh script, so previous user-edited names are
      // no longer relevant.
      if (ttsMode && get().ttsVoiceCount > 0) {
        get()._autoParseSpkeakerNames(result.enhanced, true)
      }
    } catch (e) {
      if (!imageEnhancementRequestIsCurrent()) {
        finishStaleImageEnhancement()
        return
      }
      console.error('Failed to enhance prompt:', e)
      const message = e instanceof Error ? e.message : 'Prompt enhancement failed'
      const draftHistoryId = _record(e).draft_history_id
      set(s => ({
        ...(typeof draftHistoryId === 'string' && draftHistoryId ? {
          params: {
            ...s.params,
            _prompt_enhancement: {
              version: 1,
              state: 'failed',
              original_prompt: s.params.prompt,
              error: message,
              draft_history_id: draftHistoryId,
            },
          },
        } : {}),
        isEnhancing: false,
        promptEnhanceError: `Prompt enhancement failed: ${message}`,
      }))
    }
  },

  // Director (Music Video Director)
  sidebarMode: 'studio' as const,
  directorStep: 'upload',
  directorAudioFile: null,
  directorAudioPath: null,
  directorAnalysis: null,
  directorPlannedClips: [],
  directorUseLyricsContext: false,
  directorExpectedSingerCount: null,
  setDirectorExpectedSingerCount: (count) => set({
    directorExpectedSingerCount: count === null
      || (Number.isInteger(count) && count >= 1 && count <= 6)
      ? count : null,
  }),
  directorMusicClipSeconds: null,
  setDirectorMusicClipSeconds: (seconds) => {
    if (seconds !== null && (!Number.isFinite(seconds) || seconds <= 0)) return
    _directorMusicClipChanged = true
    set({directorMusicClipSeconds: seconds})
    _persistStickyStudioPreferences(get())
  },
  directorEnergyBias: null,
  directorClipPlans: [],
  directorSceneDescription: '',
  directorLoading: false,
  directorLoadingMessage: null,
  directorAudioPreview: null,
  directorError: null,
  directorReferenceImage: null,
  directorReferenceImagePath: null,
  directorH3References: [],
  directorH3ReferenceDetail: 'match' as const,
  setDirectorH3References: (references) => set({ directorH3References: references }),
  setDirectorH3ReferenceDetail: (detail) => set({ directorH3ReferenceDetail: detail }),
  directorCharacterRefs: [],
  directorCharacterRefPaths: [],
  directorCharacterRefLabels: [],
  directorLocationRefs: [],
  directorLocationRefPaths: [],
  directorLocationRefLabels: [],
  directorVoiceRef: null,
  directorVoiceRefPath: null,
  directorIdentityGuidanceScale: 3.0,
  setDirectorVoiceRef: (file) => {
    if (file) {
      set({ directorVoiceRef: file, directorVoiceRefPath: null })
    } else {
      set({ directorVoiceRef: null, directorVoiceRefPath: null })
    }
  },
  setDirectorIdentityGuidanceScale: (v) => set({ directorIdentityGuidanceScale: v }),
  directorClipImages: [],
  directorSetClipImage: (clipIndex, file) => set(s => {
    const remaining = s.directorClipImages.filter(
      image => image.clipIndex !== clipIndex,
    )
    if (!file) return { directorClipImages: remaining }
    const image: DirectorClipImage = {
      clipIndex,
      prompt: s.directorClipPlans[clipIndex]?.image_prompt || '',
      file,
      filename: file.name,
    }
    return {
      directorClipImages: [...remaining, image].sort(
        (left, right) => left.clipIndex - right.clipIndex,
      ),
    }
  }),
  directorImageGenProgress: null,
  directorSpeakers: [],
  directorSpeakerMappings: [],
  // Defaults per user preference (2026-06): Auto ON (hands-off pipeline is
  // the common flow), Seamless OFF (separate per-clip generations are easier
  // to retake/review than one rolling-window render).
  directorAutoMode: true,
  directorSeamless: false,
  directorShotImageGuidance: 'auto' as DirectorShotImageGuidance,
  directorLlmLog: [],
  directorSkill: null,
  directorMusicSource: null,
  directorMusicModel: DEFAULT_MUSIC_MODEL,
  directorSongDescription: '',
  directorSongInstrumental: false,
  directorSongStyle: '',
  directorSongLyrics: '',
  directorSongDuration: 120,
  directorTrackGenerating: false,
  setDirectorMusicSource: (s) => set({ directorMusicSource: s }),
  setDirectorUseLyricsContext: (enabled) => set(s => {
    if (s.directorUseLyricsContext === enabled) return {}
    const promptPlanningStarted = ['plan', 'review', 'generate_images', 'plan_video', 'review_video']
      .includes(s.directorStep)
    return {
      directorUseLyricsContext: enabled,
      ...(s.directorSkill === 'music_video' ? {
        // These prompts were generated under the previous setting. Keep the
        // audio analysis and beat-aligned timeline so the user can re-plan
        // visuals without re-uploading or re-analyzing the song.
        directorClipPlans: [],
        directorClipImages: [],
        directorImageGenProgress: null,
        directorError: null,
        ...(promptPlanningStarted ? { directorStep: 'style' as const } : {}),
      } : {}),
    }
  }),
  setDirectorMusicModel: (modelType) => {
    set({
      directorMusicModel: modelType,
      // Do not retain a song plan written for the previous generator.
      directorSongStyle: '',
      directorSongLyrics: '',
    })
    _persistStickyStudioPreferences(get())
  },
  setDirectorSongDescription: (v) => set({ directorSongDescription: v }),
  setDirectorSongInstrumental: (v) => set({ directorSongInstrumental: v }),
  setDirectorSongStyle: (v) => set({ directorSongStyle: v }),
  setDirectorSongLyrics: (v) => set({ directorSongLyrics: v }),
  setDirectorSongDuration: (v) => set({ directorSongDuration: v }),
  directorResolution: '720p' as ResolutionPreset,
  directorAspectRatio: '16:9' as AspectRatio,
  directorVideoInferenceStepsByModel: {},
  directorVideoMaxShotFramesByModel: {},
  directorH3TurboModeByModel: {},
  directorH3ExperimentalLorasByModel: {},
  directorH3TurboPresetByModel: {},
  directorH3SolModeByModel: {},
  directorH3SlaModeByModel: {},
  directorH3VedaModeByModel: {},
  directorH3FirstBlockCacheByModel: {},
  directorH3FirstBlockCacheMultiplierByModel: {},
  directorH3FirstBlockCacheWarmupByModel: {},
  shortFilmCharacters: [],
  shortFilmPath: null,
  shortFilmTargetDuration: 30,
  shortFilmNarrative: false,
  llmStreamText: '',
  llmStreamDone: true,
  pipelineId: null,
  pipelineStatus: null,
  pipelinePolling: false,
  directorSourcePipelineId: null,
  directorProjectId: null,
  setDirectorAutoMode: (v) => set({ directorAutoMode: v }),
  setDirectorSeamless: (v) => set({ directorSeamless: v }),
  setDirectorShotImageGuidance: (v) => set({
    directorShotImageGuidance: v,
    // Selecting "None" must not leave generated images from an earlier
    // choice silently attached to manual video jobs. Users can add fresh
    // per-scene uploads from the review screen after making this choice.
    ...(v === 'prompt_only' ? {
      directorClipImages: [],
      directorImageGenProgress: null,
    } : {}),
  }),
  directorAppendLlmLog: (stage, text) => set(s => {
    const t = (text || '').trim()
    if (!t) return {}
    const last = s.directorLlmLog[s.directorLlmLog.length - 1]
    // Skip exact repeats (the poll can fire the done-transition more than
    // once for the same stream when stages restart back-to-back).
    if (last && last.stage === stage && last.text === t) return {}
    return { directorLlmLog: [...s.directorLlmLog, { stage, text: t }] }
  }),
  setDirectorSkill: (skill) => {
    const previous = get()
    const newProject = previous.directorSkill === null
      && previous.directorStep === 'upload'
      && !previous.directorAudioFile && !previous.directorAudioPath
      && !previous.directorProjectId && !previous.directorSourcePipelineId
      && !previous.directorQueueEditingEntryId && previous.directorClipPlans.length === 0
    set({ directorSkill: skill })
    // Studio's last video choice is not a Director default. Initialize only
    // a new project; returning to a draft or opening a saved project keeps
    // its selected model, and explicitly hidden models remain hidden.
    const preferred = previous.models.find(model => model.model_type === DEFAULT_DIRECTOR_VIDEO_MODEL)
    if (newProject && preferred
      && isModelEnabledInScope(preferred.model_type, previous.enabledModels, previous.modelVisibilityOverrides, 'video:references')
      && (!preferred.nsfw_only || previous.servicesConfig?.nsfw_mode)
      && preferred.director?.video[skill === 'music_video' ? 'music_video' : 'short_film_story'].compatible
      && (!previous.directorSeamless || preferred.director?.video.seamless.compatible)) {
      get().selectDirectorVideoModel(preferred.model_type)
    }
    const state = get()
    const selectedVideoModel = state.selectedModelPerMode.video || DEFAULT_DIRECTOR_VIDEO_MODEL
    const selectedVideoDefinition = state.models.find(
      model => model.model_type === selectedVideoModel,
    )
    if (directorModelUsesFixedMediaStrength(
      selectedVideoModel,
      selectedVideoDefinition?.architecture,
    )) {
      if (state.params.input_video_strength !== 1.0) {
        state.setParam('input_video_strength', 1.0)
      }
      return
    }
    // Music director default for image-to-video reference strength is
    // 0.7 (loosens the lock to the start frame so motion can develop
    // naturally) rather than 1.0 (rigid frame). Only initialize when
    // the param is unset OR still at the global 1.0 default — preserves
    // any value the user has already adjusted in this session.
    //
    // Goes through setParam (not a direct `params` write) so the value
    // propagates into savedParamsPerMode.video — that's what the
    // Director pipeline reads when building video_params for the
    // submission. Without this routing the slider would show 0.7 but
    // the pipeline would still send 1.0.
    if (skill === 'music_video') {
      const current = get().params.input_video_strength
      if (current == null || current === 1.0) {
        get().setParam('input_video_strength', 0.7)
      }
    }
  },
  setDirectorResolution: (preset) => set({ directorResolution: preset }),
  setDirectorAspectRatio: (ratio) => set({ directorAspectRatio: ratio }),
  setDirectorVideoInferenceSteps: (modelType, steps) => set(s => {
    const next = { ...s.directorVideoInferenceStepsByModel }
    if (steps == null || !Number.isFinite(steps)) {
      delete next[modelType]
    } else {
      next[modelType] = Math.max(1, Math.min(50, Math.round(steps)))
    }
    return { directorVideoInferenceStepsByModel: next }
  }),
  setDirectorVideoMaxShotFrames: (modelType, frames) => {
    _directorGpuLimitsChanged = true
    const next = { ...get().directorVideoMaxShotFramesByModel }
    if (frames == null || !Number.isFinite(frames) || frames <= 0) {
      delete next[modelType]
    } else {
      next[modelType] = Math.round(frames)
    }
    set({ directorVideoMaxShotFramesByModel: next })
    _persistStickyStudioPreferences(get())
  },
  setDirectorH3ExperimentalLoras: (modelType, enabled) => set(s => ({
    directorH3ExperimentalLorasByModel: {
      ...s.directorH3ExperimentalLorasByModel,
      [modelType]: enabled === true,
    },
  })),
  setDirectorH3TurboMode: (modelType, enabled) => set(s => ({
    directorH3TurboModeByModel: {
      ...s.directorH3TurboModeByModel,
      [modelType]: enabled,
    },
  })),
  setDirectorH3TurboPreset: (modelType, presetId) => set(s => ({
    directorH3TurboPresetByModel: {
      ...s.directorH3TurboPresetByModel,
      [modelType]: presetId,
    },
  })),
  initializeDirectorH3Turbo: (modelType, options) => {
    const state = get()
    const option = options.minimax_h3_turbo
    if (!option?.default_enabled || state.directorH3TurboModeByModel[modelType] != null) return
    const preset = option.presets.find(item => item.id === option.preset_id)
    if (!preset) return
    const current = state.savedLoraPerMode.video
    const managedFiles = new Set(option.presets.map(item => item.filename))
    const loras = (current?.activated_loras || []).filter(name => !managedFiles.has(name))
    const weights = { ...current?.loraWeights }
    for (const name of managedFiles) delete weights[name]
    loras.push(preset.filename)
    weights[preset.filename] = [preset.weight]
    const available = [...new Set([...(current?.availableLoras || []), preset.filename])]
    state.directorSetLora('video', loras, loras.map(name => (
      (weights[name] || [1]).map(value => value.toFixed(2)).join(';')
    )).join(' '), weights, available)
    state.setDirectorH3TurboPreset(modelType, preset.id)
    state.setDirectorH3TurboMode(modelType, true)
    state.setDirectorVideoInferenceSteps(modelType, preset.steps)
  },
  setDirectorH3SolMode: (modelType, enabled) => set(s => ({
    directorH3SolModeByModel: {
      ...s.directorH3SolModeByModel,
      [modelType]: enabled,
    },
    ...(enabled ? {
      directorH3SlaModeByModel: { ...s.directorH3SlaModeByModel, [modelType]: false },
      directorH3VedaModeByModel: { ...s.directorH3VedaModeByModel, [modelType]: false },
    } : {}),
  })),
  setDirectorH3SlaMode: (modelType, enabled) => set(s => ({
    directorH3SlaModeByModel: {
      ...s.directorH3SlaModeByModel,
      [modelType]: enabled,
    },
    ...(enabled ? {
      directorH3SolModeByModel: { ...s.directorH3SolModeByModel, [modelType]: false },
      directorH3VedaModeByModel: { ...s.directorH3VedaModeByModel, [modelType]: false },
    } : {}),
  })),
  setDirectorH3VedaMode: (modelType, enabled) => set(s => ({
    directorH3VedaModeByModel: {
      ...s.directorH3VedaModeByModel,
      [modelType]: enabled,
    },
    ...(enabled ? {
      directorH3SolModeByModel: { ...s.directorH3SolModeByModel, [modelType]: false },
      directorH3SlaModeByModel: { ...s.directorH3SlaModeByModel, [modelType]: false },
    } : {}),
  })),
  setDirectorH3FirstBlockCache: (modelType, enabled) => set(s => ({
    directorH3FirstBlockCacheByModel: {
      ...s.directorH3FirstBlockCacheByModel,
      [modelType]: enabled,
    },
  })),
  setDirectorH3FirstBlockCacheMultiplier: (modelType, value) => set(s => ({
    directorH3FirstBlockCacheMultiplierByModel: {
      ...s.directorH3FirstBlockCacheMultiplierByModel,
      [modelType]: value,
    },
  })),
  setDirectorH3FirstBlockCacheWarmup: (modelType, value) => set(s => ({
    directorH3FirstBlockCacheWarmupByModel: {
      ...s.directorH3FirstBlockCacheWarmupByModel,
      [modelType]: Math.max(0, Math.min(75, Math.round(value / 5) * 5)),
    },
  })),

  selectDirectorImageModel: (modelType) => {
    if (get().selectedModelPerMode.image === modelType) return
    set(s => ({
      selectedModelPerMode: { ...s.selectedModelPerMode, image: modelType },
      // Model-specific prompts and rendered starts must never survive a
      // pre-planning model change. Keep the uploaded/analyzed source intact.
      directorClipPlans: [],
      directorClipImages: [],
      directorImageGenProgress: null,
      directorError: null,
    }))
    const s = get()
    _saveSettings({
      generationMode: s.generationMode,
      selectedModelPerMode: s.selectedModelPerMode,
      savedParamsPerMode: s.savedParamsPerMode,
      savedLoraPerMode: s.savedLoraPerMode,
      savedPromptPerMode: s.savedPromptPerMode,
    }, s.loraIdByFilename)
  },

  selectDirectorVideoModel: (modelType) => {
    const previousModel = get().selectedModelPerMode.video
    if (previousModel === modelType) return
    set(s => ({
      selectedModelPerMode: { ...s.selectedModelPerMode, video: modelType },
      // The video model determines both prompt rules and the legal frame
      // lattice. Preserve source media and analysis, but invalidate anything
      // derived downstream from those choices.
      directorClipPlans: [],
      directorClipImages: [],
      directorImageGenProgress: null,
      directorError: null,
    }))
    const selectedVideoDefinition = get().models.find(
      model => model.model_type === modelType,
    )
    if (directorModelUsesFixedMediaStrength(
      modelType,
      selectedVideoDefinition?.architecture,
    ) && get().params.input_video_strength !== 1.0) {
      get().setParam('input_video_strength', 1.0)
    }
    get().loadModelOptions(modelType)
    const current = get()
    if (
      current.directorAnalysis
      && (current.directorStep === 'structure' || current.directorStep === 'style')
    ) {
      // Rebuild clip lengths against the newly selected model without
      // re-uploading or re-transcribing the user's audio.
      void current.directorSetEnergyBias(current.directorEnergyBias)
    }
    const s = get()
    _saveSettings({
      generationMode: s.generationMode,
      selectedModelPerMode: s.selectedModelPerMode,
      savedParamsPerMode: s.savedParamsPerMode,
      savedLoraPerMode: s.savedLoraPerMode,
    }, s.loraIdByFilename)
  },

  directorSetLora: (mode, activated_loras, loras_multipliers, loraWeights, availableLoras) => {
    const s = get()
    const updatedLoraPerMode = {
      ...s.savedLoraPerMode,
      [mode]: { activated_loras, loras_multipliers, loraWeights, availableLoras },
    }
    set({ savedLoraPerMode: updatedLoraPerMode })
    _saveSettings({
      generationMode: s.generationMode,
      selectedModelPerMode: s.selectedModelPerMode,
      savedParamsPerMode: s.savedParamsPerMode,
      savedLoraPerMode: updatedLoraPerMode,
    }, s.loraIdByFilename)
  },

  directorSetSpeakerMapping: (speakerId, name, role) => {
    set(s => ({
      directorSpeakerMappings: s.directorSpeakerMappings.map(m =>
        m.speakerId === speakerId ? { ...m, name, role } : m
      ),
    }))
  },

  directorInsertSpeakerMention: (speakerId) => {
    set(s => ({
      directorSceneDescription: s.directorSceneDescription
        ? `${s.directorSceneDescription} @${speakerId}`
        : `@${speakerId}`,
    }))
  },

  setSidebarMode: (mode) => {
    if (mode === 'director') {
      const { sidebarMode, directorAudioFile } = get()
      if (sidebarMode !== 'director') {
        if (!directorAudioFile) {
          set({ sidebarMode: 'director', directorStep: 'upload', directorError: null })
        } else {
          set({ sidebarMode: 'director' })
        }
      }
      void get().loadDirectorQueue()
    } else if (mode === 'studio') {
      set({ sidebarMode: 'studio' })
    } else {
      // Editor owns the full canvas rather than living inside the Studio
      // sidebar. Close the mobile drawer as we hand the app shell over.
      set({ sidebarMode: 'editor', sidebarOpen: false, settingsOpen: false })
    }
  },

  directorUploadAndAnalyze: async (file) => {
    const localFile = file instanceof File
    set({
      directorLoading: true,
      directorLoadingMessage: localFile ? 'Uploading audio...' : 'Analyzing audio...',
      directorError: null,
      directorAudioFile: localFile ? file : new File([], file.name, { type: 'audio/wav' }),
      directorStep: 'analyze',
    })
    try {
      const uploaded = localFile ? await api.uploadAudio(file) : webMediaSource(file)
      await get().directorAnalyzeAndPlan(uploaded.path, { transcribe: true })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Upload failed'
      console.error('Director upload failed:', e)
      set({ directorLoading: false, directorLoadingMessage: null, directorError: msg, directorStep: 'upload' })
    }
  },

  directorReanalyzeTrack: async () => {
    const state = get()
    const activePipeline = Boolean(
      state.pipelineStatus
      && !['completed', 'failed', 'cancelled'].includes(state.pipelineStatus.status),
    )
    if (
      state.directorSkill !== 'music_video'
      || state.directorStep !== 'style'
      || !state.directorAudioPath
      || state.directorLoading
      || state.directorTrackGenerating
      || state.isGenerating
      || state.pipelinePolling
      || state.directorQueue?.running
      || activePipeline
    ) return

    const generatedTrack = state.directorMusicSource === 'generate'
    await get().directorAnalyzeAndPlan(state.directorAudioPath, {
      transcribe: generatedTrack ? !state.directorSongInstrumental : true,
      lyricsHint: generatedTrack && !state.directorSongInstrumental
        ? state.directorSongLyrics.trim() || undefined
        : undefined,
    })
  },

  // Shared analyze → section-classify → plan-structure chain. Works for an
  // UPLOADED track or a GENERATED one — both converge here with an audio path
  // on disk and land on the 'structure' step, so everything downstream is
  // identical regardless of where the audio came from.
  directorAnalyzeAndPlan: async (audioPath, opts) => {
    const previousStep = get().directorStep
    const transcribe = opts?.transcribe !== false
    const state = get()
    const expectedSingers = state.directorSkill === 'music_video'
      ? state.directorExpectedSingerCount
      : null
    set({
      directorAudioPath: audioPath,
      directorLoading: true,
      directorLoadingMessage: 'Analyzing audio...',
      directorError: null,
      directorStep: 'analyze',
    })
    // Poll the backend's audio-analyze status during the long synchronous
    // /audio/analyze call so the UI can show "Loading transcription model
    // (first use downloads ~300MB)..." vs "Transcribing audio..." instead of
    // a single "Analyzing audio..." for the entire first-run wait. Cleared on
    // success or failure in the finally block.
    let analyzePoll: ReturnType<typeof setInterval> | null = null
    const startAnalyzePolling = () => {
      analyzePoll = setInterval(async () => {
        try {
          const status = await api.fetchAudioAnalyzeStatus()
          if (!status.step) return  // No analyze in flight or just cleared
          set({ directorLoadingMessage: `${status.detail}...` })
        } catch { /* polling errors are non-fatal */ }
      }, 1000)
    }
    const stopAnalyzePolling = () => {
      if (analyzePoll !== null) {
        clearInterval(analyzePoll)
        analyzePoll = null
      }
    }
    try {
      startAnalyzePolling()
      let analysis = await api.analyzeAudio({
        audio_path: audioPath,
        transcribe,
        extract_vocals: transcribe,
        expected_singers: transcribe ? expectedSingers ?? undefined : undefined,
        lyrics_hint: opts?.lyricsHint || undefined,
      })
      stopAnalyzePolling()
      if (Number(analysis.duration || 0) > 60 * 60 + 0.5) {
        throw new Error('Director supports source timelines up to 60 minutes. Trim this audio to one hour or less and try again.')
      }

      // Try LLM-based section classification (falls back to heuristic)
      if (analysis.lyrics && analysis.lyrics.length > 0) {
        try {
          set({ directorLoadingMessage: 'Identifying sections (LLM)...' })
          const classified = await api.classifySections({ analysis })
          analysis = {
            ...analysis,
            sections: classified.sections,
            song_structure: classified.song_structure || null,
          }
        } catch {
          // LLM not available — keep heuristic labels
        }
      }

      set({ directorAnalysis: analysis })

      // Extract unique speakers from diarized lyrics
      const speakers: string[] = []
      if (analysis.lyrics) {
        const seen = new Set<string>()
        for (const seg of analysis.lyrics) {
          if (seg.speaker && !seen.has(seg.speaker)) {
            seen.add(seg.speaker)
            speakers.push(seg.speaker)
          }
        }
      }
      const speakerMappings: SpeakerMapping[] = speakers.map(s => ({
        speakerId: s,
        name: '',
        role: '' as const,
      }))
      set({ directorSpeakers: speakers, directorSpeakerMappings: speakerMappings })

      // Plan beat-aligned clip structure
      set({ directorLoadingMessage: 'Planning clip structure...' })
      const structure = await api.planClipStructure({
        analysis,
        ...await _directorTimelineOptions(get()),
        energy_bias: get().directorEnergyBias,
        fps: get().modelOptions?.fps ?? 16,
        frames_steps: get().modelOptions?.frames_steps ?? 4,
        frames_minimum: get().modelOptions?.frames_minimum ?? 5,
      })
      // Music Video skips the manual clip-structure review step entirely —
      // the beat-aligned clips are used as-is. Short Film keeps it.
      const skipStructure = get().directorSkill === 'music_video'
      set({
        directorPlannedClips: structure.clips,
        directorStep: skipStructure ? 'style' : 'structure',
        directorLoading: false,
        directorLoadingMessage: null,
      })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Analysis failed'
      console.error('Director analysis failed:', e)
      set({
        directorLoading: false,
        directorLoadingMessage: null,
        directorError: msg,
        directorStep: previousStep === 'style' ? 'style' : 'upload',
      })
      throw e
    } finally {
      stopAnalyzePolling()
    }
  },

  // Music Video: write the song (Style + Lyrics) from the description, with
  // the optional reference image informing the style via the vision LLM.
  // Throws on failure so the UI can surface it inline.
  directorWriteSong: async () => {
    const s = get()
    const description = s.directorSongDescription.trim()
    if (!description) return
    let refPath = s.directorReferenceImagePath
    if (!refPath && s.directorReferenceImage) {
      try {
        refPath = (await api.uploadImage(s.directorReferenceImage)).path
        set({ directorReferenceImagePath: refPath })
      } catch { /* image upload is best-effort */ }
    }
    set({ directorError: null })
    const r = await api.writeSong({
      description,
      instrumental: s.directorSongInstrumental,
      duration_seconds: s.directorSongDuration,
      reference_image_path: refPath || undefined,
      model_type: s.directorMusicModel,
    })
    set({
      directorSongStyle: r.style || '',
      directorSongLyrics: s.directorSongInstrumental ? '[Instrumental]' : (r.lyrics || ''),
    })
  },

  // Music Video: generate the track (writing the song first if the user only
  // gave a description), then hand off to the SAME analyze → plan-structure
  // chain the upload flow uses. In Auto mode, continue straight into the
  // pipeline so it's fully hands-off.
  directorGenerateTrack: async (mode = 'now') => {
    const s = get()
    const instrumental = s.directorSongInstrumental
    const description = s.directorSongDescription.trim()
    const style = s.directorSongStyle.trim()
    const lyrics = s.directorSongLyrics.trim()
    if (!description && !style && !lyrics) {
      set({ directorError: 'Describe your song (or fill in Style / Lyrics) first.' })
      return
    }
    // Upload the reference image so it can inform BOTH the music and visuals.
    let refPath = s.directorReferenceImagePath
    if (!refPath && s.directorReferenceImage) {
      try {
        refPath = (await api.uploadImage(s.directorReferenceImage)).path
        set({ directorReferenceImagePath: refPath })
      } catch { /* image upload is best-effort */ }
    }
    set({
      directorTrackGenerating: true,
      directorError: null,
      directorLoading: true,
      directorAudioPreview: null,
      directorLoadingMessage: (!style || !lyrics) && description
        ? 'Writing song…'
        : 'Preparing music generation…',
      directorStep: 'analyze',
    })
    const randomPart = typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID().replace(/-/g, '')
      : `${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`
    const musicProgressId = `music_${randomPart.slice(0, 32)}`
    let musicProgressPoll: ReturnType<typeof setInterval> | null = null
    let musicProgressActive = true
    const pollMusicProgress = async () => {
      try {
        const status = await api.fetchJobStatus(musicProgressId)
        if (!musicProgressActive || !get().directorTrackGenerating) return
        const phase = (status.phase || status.message || '').trim()
        if (status.status === 'queued') {
          set({ directorLoadingMessage: 'Music generation queued…' })
          return
        }
        if (status.status === 'running') {
          const percent = status.total_steps > 0
            ? Math.min(100, Math.max(0, Math.round((status.step / status.total_steps) * 100)))
            : Math.min(100, Math.max(0, Math.round(status.progress || 0)))
          const counter = status.total_steps > 0
            ? ` · ${status.step}/${status.total_steps} (${percent}%)`
            : status.progress > 0 ? ` · ${percent}%` : ''
          set({
            directorLoadingMessage: `${phase || 'Generating music…'}${counter}`,
            directorAudioPreview: status.audio_preview ?? null,
          })
        }
      } catch {
        // The render job is registered after optional LLM song writing. A
        // temporary 404 here simply means the writing/preparation phase is
        // still active; keep the current status and try again.
      }
    }
    try {
      // The POST remains blocking so the existing analyze → plan handoff is
      // unchanged, but the browser reserves its render id and polls the normal
      // job endpoint for live model-loading, denoising, and decoding progress.
      const trackPromise = api.generateMusic({
        description: description || undefined,
        style: style || undefined,
        lyrics: instrumental ? '[Instrumental]' : (lyrics || undefined),
        instrumental,
        duration_seconds: s.directorSongDuration,
        reference_image_path: refPath || undefined,
        model_type: s.directorMusicModel,
        workspace: get().activeWorkspace || undefined,
        progress_id: musicProgressId,
      })
      void pollMusicProgress()
      musicProgressPoll = setInterval(() => { void pollMusicProgress() }, 1000)
      // Also reconnect the normal output card so generated music remains
      // visible in the main gallery while Director is waiting for it.
      setTimeout(() => { void get().reconnectJobs() }, 1200)
      setTimeout(() => { void get().reconnectJobs() }, 5000)
      const r = await trackPromise
      // Persist the (possibly LLM-written) song back into the editable fields.
      set({
        directorSongStyle: r.style || style,
        directorSongLyrics: instrumental ? '[Instrumental]' : (r.lyrics || lyrics),
        directorTrackGenerating: false,
        directorAudioPreview: null,
      })
      // Pre-fill the scene description from the song brief so the visual
      // planner has context. The 'style' step shows it (editable); Auto mode
      // uses it directly.
      if (!get().directorSceneDescription.trim() && description) {
        set({ directorSceneDescription: description })
      }
      // Same analyze → plan-structure chain as the upload flow. Instrumental
      // tracks skip transcription (no lyrics to find). For vocal tracks we
      // KNOW the written lyrics — seed Whisper with them so the timed
      // transcription matches what ACE-Step actually sang.
      await get().directorAnalyzeAndPlan(r.audio_path, {
        transcribe: !instrumental,
        lyricsHint: instrumental ? undefined : (r.lyrics || lyrics || undefined),
      })
      // The song description doubles as the scene description, so the manual
      // 'style' step isn't needed — proceed straight to planning. Auto runs the
      // full server-side pipeline; manual runs the frontend plan→review chain.
      if (get().directorStep === 'style') {
        // A fresh generated-song idea can be held before Director planning or
        // video generation begins. Music creation still happens here because
        // the finished track and its analyzed timeline are inputs owned by the
        // queued project; the expensive Director pipeline waits for Start
        // Queue just like an uploaded-song or story project.
        if (mode === 'queue') {
          await get().startDirectorPipeline('queue')
        } else if (get().directorAutoMode) {
          await get().startDirectorPipeline()
        } else {
          await get().directorPlanPrompts()
        }
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Music generation failed'
      console.error('Director music generation failed:', e)
      set({
        directorTrackGenerating: false,
        directorLoading: false,
        directorLoadingMessage: null,
        directorError: msg,
        directorStep: 'upload',
      })
    } finally {
      musicProgressActive = false
      if (musicProgressPoll !== null) clearInterval(musicProgressPoll)
      set({ directorAudioPreview: null })
    }
  },

  directorSetEnergyBias: async (bias) => {
    const { directorAnalysis } = get()
    if (!directorAnalysis) { set({ directorEnergyBias: bias }); return }
    const requestToken = ++_directorStructureRequestToken
    set({ directorLoading: true, directorEnergyBias: bias })
    try {
      const structure = await api.planClipStructure({
        analysis: directorAnalysis,
        ...await _directorTimelineOptions(get()),
        energy_bias: bias,
        fps: get().modelOptions?.fps ?? 16,
        frames_steps: get().modelOptions?.frames_steps ?? 4,
        frames_minimum: get().modelOptions?.frames_minimum ?? 5,
      })
      if (requestToken !== _directorStructureRequestToken || get().directorAnalysis !== directorAnalysis) return
      set({ directorPlannedClips: structure.clips, directorLoading: false })
    } catch (e: unknown) {
      if (requestToken !== _directorStructureRequestToken) return
      const msg = e instanceof Error ? e.message : 'Failed to update structure'
      set({ directorLoading: false, directorError: msg })
    }
  },

  directorConfirmStructure: () => {
    set({ directorStep: 'style', directorLoading: false })
  },

  directorSetReferenceImage: (file) => set({
    directorReferenceImage: file,
    // A replacement/removal must not silently retain the durable path from a
    // previously reopened project.
    directorReferenceImagePath: null,
  }),
  directorAddCharacterRef: (file) => set(s => ({
    directorCharacterRefs: [...s.directorCharacterRefs, file],
    directorCharacterRefLabels: [...s.directorCharacterRefLabels, ''],
  })),
  directorRemoveCharacterRef: (index) => set(s => ({
    directorCharacterRefs: s.directorCharacterRefs.filter((_, i) => i !== index),
    directorCharacterRefPaths: s.directorCharacterRefPaths.filter((_, i) => i !== index),
    directorCharacterRefLabels: s.directorCharacterRefLabels.filter((_, i) => i !== index),
  })),
  directorSetCharacterRefLabel: (index, label) => set(s => {
    const labels = [...s.directorCharacterRefLabels]
    labels[index] = label
    return { directorCharacterRefLabels: labels }
  }),
  directorReorderCharacterRefs: (from, to) => set(s => {
    const refs = [...s.directorCharacterRefs]
    const paths = [...s.directorCharacterRefPaths]
    const labels = [...s.directorCharacterRefLabels]
    const [rF] = refs.splice(from, 1); refs.splice(to, 0, rF)
    const [pF] = paths.splice(from, 1); paths.splice(to, 0, pF)
    const [lF] = labels.splice(from, 1); labels.splice(to, 0, lF)
    return { directorCharacterRefs: refs, directorCharacterRefPaths: paths, directorCharacterRefLabels: labels }
  }),
  directorAddLocationRef: (file) => set(s => ({
    directorLocationRefs: [...s.directorLocationRefs, file],
    directorLocationRefLabels: [...s.directorLocationRefLabels, ''],
  })),
  directorRemoveLocationRef: (index) => set(s => ({
    directorLocationRefs: s.directorLocationRefs.filter((_, i) => i !== index),
    directorLocationRefPaths: s.directorLocationRefPaths.filter((_, i) => i !== index),
    directorLocationRefLabels: s.directorLocationRefLabels.filter((_, i) => i !== index),
  })),
  directorSetLocationRefLabel: (index, label) => set(s => {
    const labels = [...s.directorLocationRefLabels]
    labels[index] = label
    return { directorLocationRefLabels: labels }
  }),
  directorReorderLocationRefs: (from, to) => set(s => {
    const refs = [...s.directorLocationRefs]
    const paths = [...s.directorLocationRefPaths]
    const labels = [...s.directorLocationRefLabels]
    const [rF] = refs.splice(from, 1); refs.splice(to, 0, rF)
    const [pF] = paths.splice(from, 1); paths.splice(to, 0, pF)
    const [lF] = labels.splice(from, 1); labels.splice(to, 0, lF)
    return { directorLocationRefs: refs, directorLocationRefPaths: paths, directorLocationRefLabels: labels }
  }),

  directorSetSceneDescription: (prompt) => set({ directorSceneDescription: prompt }),

  // Helper: upload all Director reference images (main + characters + locations)
  _uploadDirectorRefs: async () => {
    const s = get()
    // Upload main reference
    let refImagePath = s.directorReferenceImagePath
    if (s.directorReferenceImage && !refImagePath) {
      const uploaded = await api.uploadImage(s.directorReferenceImage)
      refImagePath = uploaded.path
      set({ directorReferenceImagePath: refImagePath })
    }
    // Upload character refs
    const charPaths = [...s.directorCharacterRefPaths]
    for (let i = charPaths.length; i < s.directorCharacterRefs.length; i++) {
      const uploaded = await api.uploadImage(s.directorCharacterRefs[i])
      charPaths.push(uploaded.path)
    }
    if (charPaths.length > s.directorCharacterRefPaths.length) {
      set({ directorCharacterRefPaths: charPaths })
    }
    // Upload location refs
    const locPaths = [...s.directorLocationRefPaths]
    for (let i = locPaths.length; i < s.directorLocationRefs.length; i++) {
      const uploaded = await api.uploadImage(s.directorLocationRefs[i])
      locPaths.push(uploaded.path)
    }
    if (locPaths.length > s.directorLocationRefPaths.length) {
      set({ directorLocationRefPaths: locPaths })
    }
    return { refImagePath, charPaths, locPaths }
  },

  directorPlanPrompts: async () => {
    const { directorPlannedClips, directorSceneDescription, directorAnalysis } = get()
    if (!directorPlannedClips.length || !directorSceneDescription.trim()) return
    set({ directorLoading: true, directorError: null, directorStep: 'plan' })
    try {
      // Upload all reference images
      const { refImagePath, charPaths, locPaths } = await get()._uploadDirectorRefs()
      const { directorCharacterRefLabels: charLabels, directorLocationRefLabels: locLabels } = get()
      const extraRefs = {
        ...(charPaths.length > 0 ? { character_ref_paths: charPaths, character_ref_labels: charLabels } : {}),
        ...(locPaths.length > 0 ? { location_ref_paths: locPaths, location_ref_labels: locLabels } : {}),
      }
      const generateShotImages = _directorUsesGeneratedShotImages(get())
      const promptType = generateShotImages ? 'both' : 'video'

      // Build speaker_mappings from user-assigned names (only those with names filled in)
      const speakerMappings: Record<string, { name: string; role: string }> = {}
      for (const m of get().directorSpeakerMappings) {
        if (m.name.trim()) {
          speakerMappings[m.speakerId] = { name: m.name, role: m.role }
        }
      }

      // Generate both image and video prompts
      // ?? not || — an explicit user-toggled `false` must be respected
      // (legacy v1 path); only fall back to true when servicesConfig
      // hasn't loaded yet or the field is undefined.
      const useV2 = get().servicesConfig?.use_director_v2 ?? true
      const timelineOptions = await _directorTimelineOptions(get())
      let plans: ClipPlan[]
      let timeline = directorPlannedClips

      if (useV2) {
        // Director v2: structured planning → rendering → validation
        const result = await api.directorV2Plan({
          skill_type: 'music_video',
          ...timelineOptions,
          clips: directorPlannedClips,
          scene_description: directorSceneDescription,
          lyrics: directorAnalysis?.lyrics ?? undefined,
          use_lyrics_context: get().directorUseLyricsContext,
          bpm: directorAnalysis?.bpm ?? 120,
          reference_image_path: refImagePath ?? undefined,
          ...extraRefs,
          speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
          prompt_type: promptType,
        })
        plans = result.clip_plans
        timeline = result.planned_clips || timeline
      } else {
        // Legacy: direct LLM prompt generation
        const result = await api.planClipPromptsAndImages({
          clips: directorPlannedClips,
          ...timelineOptions,
          scene_description: directorSceneDescription,
          lyrics: directorAnalysis?.lyrics ?? undefined,
          use_lyrics_context: get().directorUseLyricsContext,
          bpm: directorAnalysis?.bpm ?? 120,
          reference_image_path: refImagePath,
          ...extraRefs,
          speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
          prompt_type: promptType,
        })
        plans = result.clip_plans
        timeline = result.planned_clips || timeline
      }
      set({
        directorClipPlans: plans,
        directorPlannedClips: timeline,
        directorClipImages: [],
        directorStep: generateShotImages ? 'review' : 'review_video',
        directorLoading: false,
      })

      // Auto mode follows the image selector: generate consistent scene starts
      // with a concrete image model, or go directly to prompt-only video when
      // the selector is None.
      if (get().directorAutoMode) {
        if (generateShotImages) {
          get().directorGenerateStartImages()
        } else {
          get().directorGenerate()
        }
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Planning failed'
      console.error('Director planning failed:', e)
      set({ directorLoading: false, directorError: msg, directorStep: 'style' })
    }
  },

  directorPlanVideoPrompts: async () => {
    const { directorPlannedClips, directorSceneDescription, directorAnalysis, directorClipPlans, directorReferenceImagePath } = get()
    if (!directorPlannedClips.length || !directorClipPlans.length) return
    set({ directorLoading: true, directorError: null, directorStep: 'plan_video' })
    try {
      // Build speaker_mappings
      const speakerMappings: Record<string, { name: string; role: string }> = {}
      for (const m of get().directorSpeakerMappings) {
        if (m.name.trim()) {
          speakerMappings[m.speakerId] = { name: m.name, role: m.role }
        }
      }

      // Phase 2: generate video prompts, passing existing image prompts as context
      const existingImagePrompts = directorClipPlans.map(p => p.image_prompt || '')
      const { directorCharacterRefPaths: crp, directorLocationRefPaths: lrp } = get()
      const result = await api.planClipPromptsAndImages({
        clips: directorPlannedClips,
        scene_description: directorSceneDescription,
        lyrics: directorAnalysis?.lyrics ?? undefined,
        use_lyrics_context: get().directorUseLyricsContext,
        bpm: directorAnalysis?.bpm ?? 120,
        reference_image_path: directorReferenceImagePath,
        ...(crp.length > 0 ? { character_ref_paths: crp } : {}),
        ...(lrp.length > 0 ? { location_ref_paths: lrp } : {}),
        speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
        prompt_type: 'video',
        existing_image_prompts: existingImagePrompts,
      })
      // Merge video prompts into existing clip plans
      const updatedPlans = directorClipPlans.map((plan, i) => ({
        ...plan,
        video_prompt: result.clip_plans[i]?.video_prompt || '',
      }))
      set({
        directorClipPlans: updatedPlans,
        directorStep: 'review_video',
        directorLoading: false,
      })

      // Auto-mode: skip review, apply to editor and start generation
      if (get().directorAutoMode) {
        get().directorGenerate()
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Video prompt planning failed'
      console.error('Director video planning failed:', e)
      set({ directorLoading: false, directorError: msg, directorStep: 'generate_images' })
    }
  },

  directorEditClipPlan: (index, field, value) => {
    set(s => {
      const plans = [...s.directorClipPlans]
      if (plans[index]) {
        plans[index] = { ...plans[index], [field]: value }
      }
      return { directorClipPlans: plans }
    })
  },

  directorGenerateStartImages: async () => {
    const { directorClipPlans, directorPlannedClips, params, selectedModelPerMode, savedParamsPerMode, savedLoraPerMode, directorResolution, directorAspectRatio, directorSceneDescription } = get()
    if (!directorClipPlans.length) return

    // Use this model's defaults and only its own saved image-mode overrides.
    const imageModel = selectedModelPerMode.image || 'flux2_klein_9b'
    const [imageOptions, imageDefaults] = await Promise.all([
      api.fetchModelOptions(imageModel).catch(() => null),
      api.fetchDefaults(imageModel).catch((): Record<string, unknown> => ({})),
    ])
    const imageCapability = get().models.find(model => model.model_type === imageModel)?.director
    const directorRes = resolveResolution(
      imageOptions,
      directorResolution,
      directorAspectRatio,
    )
    const matchingImageParams = savedParamsPerMode.image?.model_type === imageModel
      ? savedParamsPerMode.image : {}
    const imageParams = {
      num_inference_steps: Number(matchingImageParams.num_inference_steps
        ?? imageDefaults.num_inference_steps ?? imageOptions?.default_num_inference_steps ?? 4),
      guidance_scale: Number(matchingImageParams.guidance_scale ?? imageDefaults.guidance_scale ?? 1),
      resolution: directorRes,
    }
    const imageLora = savedLoraPerMode.image

    const buildImgPostProc = (): Record<string, unknown> => {
      const pp: Record<string, unknown> = {}
      const imgSpatial = sanitizeH3VaeUpsampling(
        get().directorImageSpatialUpsampling,
        imageOptions,
        1,
      )
      if (imgSpatial) pp.spatial_upsampling = imgSpatial
      const imgGrainIntensity = get().directorImageFilmGrainIntensity
      if (imgGrainIntensity > 0) {
        pp.film_grain_intensity = imgGrainIntensity
        pp.film_grain_saturation = get().directorImageFilmGrainSaturation
      }
      return pp
    }

    // Submit one image generation, poll to completion, download the result as a File.
    const genImage = async (prompt: string, refs: string[], label: string): Promise<{ file: File; filename: string }> => {
      const maxRefs = imageCapability?.max_image_refs
      const imageRefs = maxRefs && maxRefs > 0 ? refs.slice(0, maxRefs) : refs
      const genParams = {
        model_type: imageModel,
        prompt,
        image_refs: imageRefs,
        image_mode: 1,
        num_inference_steps: imageParams.num_inference_steps,
        guidance_scale: imageParams.guidance_scale,
        // Unified editors such as Qwen 2.1 use I; older main-image editors use KI.
        video_prompt_type: imageRefs.length ? (imageCapability?.image_reference_mode ?? 'KI') : '',
        resolution: imageParams.resolution,
        seed: -1,
        settings_version: 2.52,
        generation_mode: 'image',
        repeat_generation: 1,
        negative_prompt: '',
        video_length: 1,
        activated_loras: imageLora?.activated_loras || params.activated_loras || [],
        loras_multipliers: imageLora?.loras_multipliers || params.loras_multipliers || '',
        ...buildImgPostProc(),
      }
      const { job_id } = await api.submitGeneration(genParams)
      let outputFiles: string[] = []
      let attempts = 0
      const maxAttempts = 300  // 300 × 2s = 10 minutes
      while (attempts < maxAttempts) {
        await new Promise(r => setTimeout(r, 2000))
        const status = await api.fetchJobStatus(job_id)
        if (status.status === 'completed') { outputFiles = status.output_files; break }
        if (status.status === 'failed') throw new Error(status.error || `${label} generation failed`)
        attempts++
      }
      if (attempts >= maxAttempts) throw new Error(`${label} generation timed out`)
      if (outputFiles.length === 0) throw new Error(`No output file for ${label}`)
      const filename = outputFiles[0]
      const imgRes = await fetch(api.getFileUrl(filename))
      const blob = await imgRes.blob()
      const file = new File([blob], filename, { type: blob.type || 'image/png' })
      return { file, filename }
    }

    // Auto-unload LLM before GPU-heavy image generation to free VRAM
    if (get().llmStatus?.loaded) {
      try {
        await api.unloadLlm()
        set({ llmStatus: { loaded: false, model_id: null, device: null, provider: '' } })
      } catch { /* best-effort */ }
    }

    set({ directorStep: 'generate_images', directorLoading: true, directorError: null, directorClipImages: [], directorImageGenProgress: null })

    try {
      // If no reference image was provided, generate a single establishing /
      // "anchor" image from the scene description and adopt it as the reference,
      // so every clip's start image shares a consistent look.
      let anchorMade = false
      if (!get().directorReferenceImage && !get().directorReferenceImagePath) {
        anchorMade = true
        set({
          directorImageGenProgress: {
            current: 0,
            total: directorClipPlans.length + 1,
            currentClipLabel: 'Establishing image…',
            status: 'generating',
          },
        })
        const anchorPrompt = directorSceneDescription.trim() || directorClipPlans[0]?.image_prompt || 'cinematic establishing shot'
        const { file: anchorFile } = await genImage(anchorPrompt, [], 'Establishing image')
        // Adopt as the reference image (uploaded just below via _uploadDirectorRefs).
        set({ directorReferenceImage: anchorFile, directorReferenceImagePath: null })
      }

      // Upload all reference images (main/anchor + character + location)
      const { refImagePath: refPath, charPaths, locPaths } = await get()._uploadDirectorRefs()
      const allRefs = [refPath, ...charPaths, ...locPaths].filter(Boolean) as string[]

      const total = directorClipPlans.length + (anchorMade ? 1 : 0)
      const base = anchorMade ? 1 : 0
      const generatedImages: DirectorClipImage[] = []

      // Generate one start image per clip sequentially.
      for (let i = 0; i < directorClipPlans.length; i++) {
        const clip = directorPlannedClips[i]
        const plan = directorClipPlans[i]
        const clipLabel = `Clip ${i + 1} (${clip?.section_label || 'verse'})`
        set({
          directorImageGenProgress: { current: base + i, total, currentClipLabel: clipLabel, status: 'generating' },
        })
        const { file, filename } = await genImage(plan.image_prompt, allRefs, clipLabel)
        generatedImages.push({ clipIndex: i, prompt: plan.image_prompt, file, filename })
        set({ directorClipImages: [...generatedImages] })
      }

      set({
        directorImageGenProgress: { current: total, total, currentClipLabel: '', status: 'done' },
        directorLoading: false,
      })

      // Video prompts already generated in the combined LLM pass — go straight to review
      const hasVideoPrompts = get().directorClipPlans.some(p => p.video_prompt)
      if (hasVideoPrompts) {
        set({ directorStep: 'review_video' })
        if (get().directorAutoMode) {
          get().directorGenerate()
        }
      } else {
        // Fallback: if video prompts are missing, plan them separately
        get().directorPlanVideoPrompts()
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Image generation failed'
      console.error('Director image generation failed:', e)
      set({
        directorLoading: false,
        directorError: msg,
        directorImageGenProgress: get().directorImageGenProgress
          ? { ...get().directorImageGenProgress!, status: 'error' }
          : null,
      })
    }
  },

  directorApplyToClips: () => {
    const { directorClipPlans, directorPlannedClips, directorAnalysis, directorClipImages,
            directorAudioPath, directorAudioFile, directorSeamless,
            selectedModelPerMode, savedParamsPerMode, savedLoraPerMode } = get()
    if (!directorClipPlans.length) return

    // Use saved video-mode settings if available
    const videoModel = selectedModelPerMode.video || DEFAULT_DIRECTOR_VIDEO_MODEL
    const videoParams = savedParamsPerMode.video
      ? { ...savedParamsPerMode.video }
      : {}
    const directorSteps = get().directorVideoInferenceStepsByModel[videoModel]
    if (directorSteps != null) videoParams.num_inference_steps = directorSteps
    const videoLora = savedLoraPerMode.video

    const directorVideoOptions = get().modelOptions?.model_type === videoModel
      ? get().modelOptions
      : null
    const isH3Video = videoModel.startsWith('minimax_h3')
    const fps = isH3Video ? (directorVideoOptions?.fps ?? 24) : (directorVideoOptions?.fps ?? 16)
    const totalDuration = directorAnalysis?.duration ?? 180
    // Director can now build restart-safe long-form projects up to one hour.
    // Uploaded soundtracks retain their exact duration; generated music is
    // still bounded earlier by the selected music model's native limit.
    const totalDurationCapped = Math.min(totalDuration, 60 * 60)

    // Build clips with per-clip durations and images
    const clips: MultiClip[] = directorClipPlans.map((plan, i) => {
      const plannedClip = directorPlannedClips[i]
      const clipImage = directorClipImages.find(img => img.clipIndex === i)

      // Seamless mode: use next clip's start image as this clip's end image
      let endImage: File | null = null
      if (directorSeamless && i < directorClipPlans.length - 1) {
        const nextClipImage = directorClipImages.find(img => img.clipIndex === i + 1)
        endImage = nextClipImage?.file ?? null
      }

      return {
        prompt: plan.video_prompt,
        startImage: clipImage?.file ?? null,
        startImagePath: null,
        endImage,
        endImagePath: null,
        durationFrames: plannedClip?.duration_frames,
      }
    })

    // Build per-clip frame counts for variable-duration support
    const requestedClipFrames = clips.map(
      c => c.durationFrames ?? Math.round(5 * fps),
    )
    const perClipFrames = isH3Video
      ? normalizeH3ClipFrameSchedule(
          requestedClipFrames,
          directorVideoOptions?.frames_minimum ?? 124,
          directorVideoOptions?.frames_maximum ?? 345,
          directorVideoOptions?.frames_steps ?? 17,
        )
      : requestedClipFrames
    const totalFrames = perClipFrames.reduce((sum, f) => sum + f, 0)
    const maxClipFrames = Math.max(...perClipFrames)

    // Auto-set soundtrack mode with the already-uploaded audio
    const audioParams: Record<string, unknown> = {}
    if (directorAudioPath) {
      audioParams.audio_prompt_type = 'A'
      audioParams.audio_guide = directorAudioPath
    }

    set(s => ({
      params: {
        ...s.params,
        ...(videoModel ? { model_type: videoModel } : {}),
        ...(videoParams || {}),
        ...(videoLora ? { activated_loras: videoLora.activated_loras, loras_multipliers: (videoLora.loras_multipliers || '').split(' ').map(m => m.split(';')[0]).join(' ') } : {}),
        image_mode: 2,
        video_length: totalFrames,
        sliding_window_size: maxClipFrames,
        per_clip_frames: perClipFrames,
        ...audioParams,
      },
      clips,
      singlePromptMode: false,
      durationSeconds: totalDurationCapped,
      slidingWindowSeconds: maxClipFrames / fps,
      audioGuideFilename: directorAudioFile?.name ?? null,
      sidebarMode: 'studio' as const,
    }))
  },

  directorGenerate: () => {
    void get().startDirectorPipeline(
      get().directorQueueEditingEntryId
        || get().pipelinePolling
        || get().isGenerating
        || get().directorQueue?.running
        ? 'queue' : 'now',
    )
  },

  directorReset: () => {
    set({
      sidebarMode: 'studio' as const,
      directorStep: 'upload',
      directorAudioFile: null,
      directorAudioPath: null,
      directorAnalysis: null,
      directorPlannedClips: [],
      directorUseLyricsContext: false,
      directorExpectedSingerCount: null,
      directorEnergyBias: null,
      directorClipPlans: [],
      directorSceneDescription: '',
      directorLoading: false,
      directorError: null,
      directorReferenceImage: null,
      directorReferenceImagePath: null,
      directorH3References: [],
      directorH3ReferenceDetail: 'match' as const,
      directorCharacterRefs: [],
      directorCharacterRefPaths: [],
      directorCharacterRefLabels: [],
      directorLocationRefs: [],
      directorLocationRefPaths: [],
      directorLocationRefLabels: [],
      directorVoiceRef: null,
      directorVoiceRefPath: null,
      directorClipImages: [],
      directorImageGenProgress: null,
      directorSpeakers: [],
      directorSpeakerMappings: [],
      directorAutoMode: true,
      directorSeamless: false,
      directorShotImageGuidance: 'auto' as DirectorShotImageGuidance,
      directorLlmLog: [],
      directorSkill: null,
      directorMusicSource: null,
      directorSongDescription: '',
      directorSongInstrumental: false,
      directorSongStyle: '',
      directorSongLyrics: '',
      directorSongDuration: 120,
      directorTrackGenerating: false,
      shortFilmCharacters: [],
      shortFilmPath: null,
      shortFilmTargetDuration: 30,
      shortFilmNarrative: false,
      directorSourcePipelineId: null,
      directorProjectId: null,
      directorQueueEditingEntryId: null,
    })
  },

  // --- Short Film Director actions ---

  shortFilmSetCharacters: (characters) => set({ shortFilmCharacters: characters }),
  shortFilmSetPath: (path) => set({ shortFilmPath: path }),
  shortFilmSetTargetDuration: (duration) => set({
    shortFilmTargetDuration: Math.min(60 * 60, Math.max(10, duration)),
  }),
  shortFilmSetNarrative: (v) => set({ shortFilmNarrative: v }),

  shortFilmUploadAndAnalyze: async (file) => {
    const localFile = file instanceof File
    set({
      directorLoading: true,
      directorLoadingMessage: localFile ? 'Uploading audio...' : 'Analyzing audio...',
      directorError: null,
      directorAudioFile: localFile ? file : new File([], file.name, { type: 'audio/wav' }),
      directorStep: 'analyze',
    })
    // Same polling pattern as directorUploadAndAnalyze — see comment
    // there for the full rationale on /api/v1/audio/analyze/status.
    let analyzePoll: ReturnType<typeof setInterval> | null = null
    const startAnalyzePolling = () => {
      analyzePoll = setInterval(async () => {
        try {
          const status = await api.fetchAudioAnalyzeStatus()
          if (!status.step) return
          set({ directorLoadingMessage: `${status.detail}...` })
        } catch { /* polling errors are non-fatal */ }
      }, 1000)
    }
    const stopAnalyzePolling = () => {
      if (analyzePoll !== null) {
        clearInterval(analyzePoll)
        analyzePoll = null
      }
    }
    try {
      const uploaded = localFile ? await api.uploadAudio(file) : webMediaSource(file)
      set({ directorAudioPath: uploaded.path, directorLoadingMessage: 'Analyzing audio...' })

      startAnalyzePolling()
      const analysis = await api.analyzeAudio({
        audio_path: uploaded.path,
        transcribe: true,
        extract_vocals: true,
      })
      stopAnalyzePolling()

      if (Number(analysis.duration || 0) > 60 * 60 + 0.5) {
        throw new Error('Director supports source timelines up to 60 minutes. Trim this audio to one hour or less and try again.')
      }

      set({ directorAnalysis: analysis })

      // Extract unique speakers from diarized lyrics
      const speakers: string[] = []
      if (analysis.lyrics) {
        const seen = new Set<string>()
        for (const seg of analysis.lyrics) {
          if (seg.speaker && !seen.has(seg.speaker)) {
            seen.add(seg.speaker)
            speakers.push(seg.speaker)
          }
        }
      }
      const speakerMappings: SpeakerMapping[] = speakers.map(s => ({
        speakerId: s,
        name: '',
        role: 'speaking' as const,
      }))
      set({ directorSpeakers: speakers, directorSpeakerMappings: speakerMappings })

      // Plan dialogue-paced clip structure (not beat-aligned)
      set({ directorLoadingMessage: 'Planning scenes...' })
      const structure = await api.planDialogueScenes({
        analysis,
        pacing_bias: get().directorEnergyBias ?? 0,
        fps: get().modelOptions?.fps ?? 16,
        frames_steps: get().modelOptions?.frames_steps ?? 4,
        frames_minimum: get().modelOptions?.frames_minimum ?? 5,
      })
      set({
        directorPlannedClips: structure.clips,
        directorStep: 'structure',
        directorLoading: false,
        directorLoadingMessage: null,
      })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Analysis failed'
      console.error('Short film analysis failed:', e)
      set({ directorLoading: false, directorLoadingMessage: null, directorError: msg, directorStep: 'upload' })
    } finally {
      stopAnalyzePolling()
    }
  },

  shortFilmSetPacingBias: async (bias) => {
    const { directorAnalysis } = get()
    if (!directorAnalysis) return
    set({ directorLoading: true, directorEnergyBias: bias })
    try {
      const structure = await api.planDialogueScenes({
        analysis: directorAnalysis,
        pacing_bias: bias ?? 0,
        fps: get().modelOptions?.fps ?? 16,
        frames_steps: get().modelOptions?.frames_steps ?? 4,
        frames_minimum: get().modelOptions?.frames_minimum ?? 5,
      })
      set({ directorPlannedClips: structure.clips, directorLoading: false })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Failed to update structure'
      set({ directorLoading: false, directorError: msg })
    }
  },

  shortFilmPlanPrompts: async () => {
    const { directorPlannedClips, directorSceneDescription, directorAnalysis,
            shortFilmCharacters } = get()
    if (!directorPlannedClips.length || !directorSceneDescription.trim()) return
    set({ directorLoading: true, directorError: null, directorStep: 'plan' })
    try {
      // Upload all reference images
      const { refImagePath, charPaths, locPaths } = await get()._uploadDirectorRefs()
      const { directorCharacterRefLabels: charLabels, directorLocationRefLabels: locLabels } = get()
      const extraRefs = {
        ...(charPaths.length > 0 ? { character_ref_paths: charPaths, character_ref_labels: charLabels } : {}),
        ...(locPaths.length > 0 ? { location_ref_paths: locPaths, location_ref_labels: locLabels } : {}),
      }
      const generateShotImages = _directorUsesGeneratedShotImages(get())
      const promptType = generateShotImages ? 'both' : 'video'

      // Build speaker mappings
      const speakerMappings: Record<string, { name: string; role: string }> = {}
      for (const m of get().directorSpeakerMappings) {
        if (m.name.trim()) {
          speakerMappings[m.speakerId] = { name: m.name, role: m.role }
        }
      }

      // Generate prompts
      // ?? not || — an explicit user-toggled `false` must be respected
      // (legacy v1 path); only fall back to true when servicesConfig
      // hasn't loaded yet or the field is undefined.
      const useV2 = get().servicesConfig?.use_director_v2 ?? true
      let plans: Array<{ video_prompt: string; image_prompt: string }>

      if (useV2) {
        const result = await api.directorV2Plan({
          skill_type: 'short_film',
          clips: directorPlannedClips,
          scene_description: directorSceneDescription,
          lyrics: directorAnalysis?.lyrics ?? undefined,
          reference_image_path: refImagePath ?? undefined,
          ...extraRefs,
          speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
          characters: shortFilmCharacters.length > 0 ? shortFilmCharacters : undefined,
          prompt_type: promptType,
        })
        plans = result.clip_plans.map(p => ({
          video_prompt: p.video_prompt || '',
          image_prompt: p.image_prompt || '',
        }))
      } else {
        const result = await api.planShortFilmPrompts({
          clips: directorPlannedClips,
          scene_description: directorSceneDescription,
          lyrics: directorAnalysis?.lyrics ?? undefined,
          reference_image_path: refImagePath,
          ...extraRefs,
          speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
          characters: shortFilmCharacters.length > 0 ? shortFilmCharacters : undefined,
          prompt_type: promptType,
        })
        plans = result.clip_plans.map(p => ({
          video_prompt: p.video_prompt || '',
          image_prompt: p.image_prompt || '',
        }))
      }
      set({
        directorClipPlans: plans,
        directorStep: generateShotImages ? 'review' : 'review_video',
        directorLoading: false,
      })

      // Auto-mode: skip review
      if (get().directorAutoMode) {
        if (generateShotImages) {
          get().directorGenerateStartImages()
        } else {
          get().directorGenerate()
        }
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Planning failed'
      console.error('Short film planning failed:', e)
      set({ directorLoading: false, directorError: msg, directorStep: 'style' })
    }
  },

  shortFilmPlanVideoPrompts: async () => {
    const { directorPlannedClips, directorSceneDescription, directorAnalysis,
            directorClipPlans, directorReferenceImagePath, shortFilmCharacters } = get()
    if (!directorPlannedClips.length || !directorClipPlans.length) return
    set({ directorLoading: true, directorError: null, directorStep: 'plan_video' })
    try {
      const speakerMappings: Record<string, { name: string; role: string }> = {}
      for (const m of get().directorSpeakerMappings) {
        if (m.name.trim()) {
          speakerMappings[m.speakerId] = { name: m.name, role: m.role }
        }
      }

      const existingImagePrompts = directorClipPlans.map(p => p.image_prompt || '')
      const { directorCharacterRefPaths: crp2, directorLocationRefPaths: lrp2 } = get()
      const result = await api.planShortFilmPrompts({
        clips: directorPlannedClips,
        scene_description: directorSceneDescription,
        lyrics: directorAnalysis?.lyrics ?? undefined,
        reference_image_path: directorReferenceImagePath,
        ...(crp2.length > 0 ? { character_ref_paths: crp2 } : {}),
        ...(lrp2.length > 0 ? { location_ref_paths: lrp2 } : {}),
        speaker_mappings: Object.keys(speakerMappings).length > 0 ? speakerMappings : undefined,
        characters: shortFilmCharacters.length > 0 ? shortFilmCharacters : undefined,
        prompt_type: 'video',
        existing_image_prompts: existingImagePrompts,
      })
      const updatedPlans = directorClipPlans.map((plan, i) => ({
        ...plan,
        video_prompt: result.clip_plans[i]?.video_prompt || '',
      }))
      set({
        directorClipPlans: updatedPlans,
        directorStep: 'review_video',
        directorLoading: false,
      })

      if (get().directorAutoMode) {
        get().directorGenerate()
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Video prompt planning failed'
      console.error('Short film video planning failed:', e)
      set({ directorLoading: false, directorError: msg, directorStep: 'generate_images' })
    }
  },

  shortFilmPlanFromStory: async () => {
    const { directorSceneDescription,
            shortFilmCharacters, shortFilmTargetDuration, shortFilmNarrative } = get()
    if (!directorSceneDescription.trim()) return
    set({ directorLoading: true, directorError: null, directorStep: 'plan', llmStreamText: '', llmStreamDone: false })
    try {
      // Upload all reference images
      const { refImagePath, charPaths, locPaths } = await get()._uploadDirectorRefs()
      const { directorCharacterRefLabels: charLabels, directorLocationRefLabels: locLabels } = get()
      const extraRefs = {
        ...(charPaths.length > 0 ? { character_ref_paths: charPaths, character_ref_labels: charLabels } : {}),
        ...(locPaths.length > 0 ? { location_ref_paths: locPaths, location_ref_labels: locLabels } : {}),
      }
      const generateShotImages = _directorUsesGeneratedShotImages(get())
      const promptType = generateShotImages ? 'both' : 'video'

      // ?? not || — an explicit user-toggled `false` must be respected
      // (legacy v1 path); only fall back to true when servicesConfig
      // hasn't loaded yet or the field is undefined.
      const useV2 = get().servicesConfig?.use_director_v2 ?? true
      let plans: Array<{ video_prompt: string; image_prompt: string }>
      let storyClips: PlannedClip[] | undefined

      if (useV2) {
        const result = await api.directorV2Plan({
          skill_type: 'short_film',
          scene_description: directorSceneDescription,
          story_description: directorSceneDescription,
          characters: shortFilmCharacters.length > 0 ? shortFilmCharacters : undefined,
          reference_image_path: refImagePath ?? undefined,
          ...extraRefs,
          target_duration: shortFilmTargetDuration,
          narrative_mode: shortFilmNarrative,
          fps: get().modelOptions?.fps ?? 24,
          frames_steps: get().modelOptions?.frames_steps ?? 4,
          frames_minimum: get().modelOptions?.frames_minimum ?? 5,
          prompt_type: promptType,
        })
        plans = result.clip_plans.map(p => ({
          video_prompt: p.video_prompt || '',
          image_prompt: p.image_prompt || '',
        }))
        // Extract clips from production plan shots
        const pp = result.production_plan
        if (pp?.shots) {
          let cumulative = 0
          storyClips = pp.shots.map((shot) => {
            const duration = shot.duration_sec || 15
            const clip = {
              start: cumulative,
              end: cumulative + duration,
              duration_frames: typeof shot.metadata?.duration_frames === 'number'
                ? shot.metadata.duration_frames
                : Math.round(duration * (get().modelOptions?.fps ?? 24)),
              section_label: shot.narrative_role || shot.scene_type || 'scene',
              energy: 0.5,
              suggested_prompt_hint: shot.ending_beat || shot.spatial_setup || '',
              beat_count: 0,
            }
            cumulative += duration
            return clip
          })
        }
      } else {
        const result = await api.planShortFilmScript({
          story_description: directorSceneDescription,
          characters: shortFilmCharacters.length > 0 ? shortFilmCharacters : undefined,
          reference_image_path: refImagePath ?? undefined,
          ...extraRefs,
          target_duration: shortFilmTargetDuration,
          narrative_mode: shortFilmNarrative,
          fps: get().modelOptions?.fps ?? 24,
          frames_steps: get().modelOptions?.frames_steps ?? 4,
          frames_minimum: get().modelOptions?.frames_minimum ?? 5,
        })
        storyClips = result.clips
        plans = result.clip_plans.map(p => ({
          video_prompt: p.video_prompt || '',
          image_prompt: p.image_prompt || '',
        }))
      }

      set({ llmStreamDone: true })

      set({
        directorPlannedClips: storyClips || get().directorPlannedClips,
        directorClipPlans: plans,
        directorStep: generateShotImages ? 'review' : 'review_video',
        directorLoading: false,
      })

      // Auto-mode: skip review steps
      if (get().directorAutoMode) {
        if (generateShotImages) {
          get().directorGenerateStartImages()
        } else {
          get().directorGenerate()
        }
      }
    } catch (e: unknown) {
      set({ llmStreamDone: true })
      const msg = e instanceof Error ? e.message : 'Story planning failed'
      console.error('Short film story planning failed:', e)
      set({ directorLoading: false, directorError: msg, directorStep: 'style' })
    }
  },

  explicitKreaBase: null,
  kreaPickerError: '',
  selectKreaCheckpoint: async (modelType) => {
    const request = ++kreaPickerRequest
    const state = get()
    const current = state.params.model_type
    const source = kreaSource(current)
    set({ kreaPickerError: '' })
    if (source === modelType) return
    const version = state.models.find(m => m.model_type === source)?.krea_identity_variants
      ?.find(v => v.variant_id === current)?.adapter_version
    if (!version) {
      state.selectModel(modelType, undefined, true)
      return
    }
    try {
      const options = await api.fetchModelOptions(modelType)
      if (request !== kreaPickerRequest || get().params.model_type !== current) return
      const variant = options.krea_identity_variants?.find(v => v.adapter_version === version)
      const reason = variant ? kreaModeReason(variant) : 'Equivalent Identity Edit mode unavailable'
      if (variant && !reason) state.selectModel(variant.variant_id)
      else set({ kreaPickerError: reason })
    } catch {
      if (request === kreaPickerRequest) set({ kreaPickerError: 'Could not check Identity Edit availability for this checkpoint.' })
    }
  },
  selectModel: (modelType, preserveEditsSince, explicitKreaBase = false) => {
    ++kreaPickerRequest
    const currentMode = get().generationMode
    const previousModelType = String(get().params.model_type || '')
    const sameKreaCheckpoint = previousModelType !== modelType && kreaSource(modelType) === kreaSource(previousModelType)
    const imageModelChanged = currentMode === 'image' && modelType !== previousModelType
    const switchesWithinH3SingularityPair = (
      (previousModelType === 'minimax_h3_singularity' && modelType === 'minimax_h3_ref2va_singularity')
      || (previousModelType === 'minimax_h3_ref2va_singularity' && modelType === 'minimax_h3_singularity')
    )
    const explicitTitlesWorkflow = currentMode === 'video' && get().studioVideoWorkflow === 'titles'
    const avatarModel = currentMode === 'video' && !explicitTitlesWorkflow && isLongCatAvatarModel({ model_type: modelType })
    const leaveAvatar = currentMode === 'video' && get().studioVideoWorkflow === 'avatar' && !avatarModel
    set(s => ({
      ...((avatarModel || leaveAvatar) ? { studioVideoWorkflow: avatarModel ? 'avatar' as const : 'frames' as const } : {}),
      explicitKreaBase: explicitKreaBase ? modelType : null, kreaPickerError: '',
      ...(modelType !== previousModelType ? { restoredWindowSelectionKey: null } : {}),
      ...(avatarModel ? {
        studioVideoModelPerCreateRoute: { ...s.studioVideoModelPerCreateRoute, avatar: modelType },
      } : {}),
      params: clearPikaFlexCacheSettings(modelType, {
        ...s.params,
        model_type: modelType,
        ...(imageModelChanged ? { _prompt_enhancement: undefined } : {}),
        ...((avatarModel || leaveAvatar) ? {
          image_mode: 0, _studio_video_workflow: avatarModel ? 'avatar' as const : 'frames' as const,
        } : {}),
        ...(avatarModel ? {
          audio_prompt_type: isMultiSpeakerAvatarModel({ model_type: modelType }) ? 'AB' : 'A',
          speakers_locations: s.params.speakers_locations || DEFAULT_AVATAR_SPEAKER_LOCATIONS,
        } : leaveAvatar ? {
          audio_prompt_type: String(s.params.audio_prompt_type || '').replace(/B/g, ''),
        } : {}),
        custom_settings: _kreaCustomSettingsForModel(s.params.custom_settings, modelType, s.kreaIdentitySettingsPerModel),
        activated_loras: sameKreaCheckpoint ? s.params.activated_loras : [],
        loras_multipliers: sameKreaCheckpoint ? s.params.loras_multipliers : '',
        ...(nativeLoraStacks[modelType] ? restoredLoras(nativeLoraStacks[modelType]) : {}),
        minimax_h3_experimental_loras: false,
        minimax_h3_turbo_mode: isPikaFlexModelType(modelType)
          ? false
          : switchesWithinH3SingularityPair ? s.params.minimax_h3_turbo_mode : undefined,
        minimax_h3_turbo_preset: isPikaFlexModelType(modelType)
          ? undefined
          : switchesWithinH3SingularityPair ? s.params.minimax_h3_turbo_preset : undefined,
      }),
      selectedModelPerMode: { ...s.selectedModelPerMode, [currentMode]: modelType },
      ...(currentMode === 'audio' ? {
        selectedModelPerAudioSubMode: {
          ...s.selectedModelPerAudioSubMode,
          [s.audioSubMode]: modelType,
        },
      } : {}),
      h3WindowPlan: null,
      ...(imageModelChanged ? { promptEnhanceError: null } : {}),
      loraWeights: nativeLoraStacks[modelType] ?? (sameKreaCheckpoint ? s.loraWeights : {}),
      availableLoras: [],
    }))
    if (isNativeKreaEdit(modelType)) rememberNativeLoras(get())
    if (avatarModel) _saveStudioVideoRoutePreferences({ route: 'auto', models: get().studioVideoModelPerCreateRoute })
    // Virtual SFX models don't have backend model options or LoRAs
    if (!sfxModelTypes.has(modelType)) {
      get().loadLoras(modelType)
      get().loadModelOptions(modelType, preserveEditsSince)
      _applyModelDefaults(get, set, modelType, preserveEditsSince)
    }
    _persistStickyStudioPreferences(get())
  },

  // Workspaces
  workspaces: [],
  activeWorkspace: 'default',
  browsingAllFolders: false,
  browsingUploads: false,
  loadWorkspaces: async () => {
    try {
      const data = await api.fetchWorkspaces()
      set({ workspaces: data.workspaces, activeWorkspace: data.active })
    } catch (e) {
      console.error('Failed to load workspaces:', e)
    }
  },
  switchWorkspace: async (name) => {
    // Virtual "Uploads" view: browse the uploads folder WITHOUT touching
    // the server-side active workspace — generations keep saving to the
    // real workspace; uploads are read-only in the gallery.
    if (name === '__uploads__' || name === '__all__') {
      set({ browsingAllFolders: name === '__all__', browsingUploads: name === '__uploads__', outputs: [], outputsTotal: 0, selectedOutput: 0, selectedOutputMeta: null })
      get().loadOutputs()
      return
    }
    try {
      await api.setActiveWorkspace(name)
      set({ browsingAllFolders: false, browsingUploads: false, activeWorkspace: name, outputs: [], outputsTotal: 0, selectedOutput: 0, selectedOutputMeta: null })
      get().loadOutputs()
      get().loadWorkspaces()
    } catch (e) {
      console.error('Failed to switch workspace:', e)
    }
  },
  createWorkspace: async (name) => {
    try {
      await api.createWorkspace(name)
      await api.setActiveWorkspace(name)
      set({ browsingAllFolders: false, browsingUploads: false, activeWorkspace: name, outputs: [], outputsTotal: 0, selectedOutput: 0, selectedOutputMeta: null })
      get().loadOutputs()
      get().loadWorkspaces()
    } catch (e) {
      console.error('Failed to create workspace:', e)
      throw e
    }
  },
  deleteWorkspace: async (name) => {
    // The server refuses 'default', refuses while anything generates, and
    // auto-switches to default when the deleted workspace was active —
    // its switched_to_default answer is authoritative (a client-side
    // activeWorkspace comparison could disagree after a desync and would
    // widen it by force-resetting state the server never changed).
    const result = await api.deleteWorkspace(name)
    if (result.switched_to_default) {
      set({ browsingAllFolders: false, browsingUploads: false, activeWorkspace: 'default', outputs: [], outputsTotal: 0, selectedOutput: 0, selectedOutputMeta: null })
      get().loadOutputs()
    } else if (get().browsingAllFolders) {
      get().loadOutputs()
    }
    get().loadWorkspaces()
  },

  storageDashboardOpen: false,
  setStorageDashboardOpen: (open) => set({ storageDashboardOpen: open }),
  worldsOpen: false,
  setWorldsOpen: (open) => set({ worldsOpen: open && get().servicesConfig?.worlds_enabled === true }),

  loraPickerSort: (() => {
    try { return localStorage.getItem('maestro_lora_picker_sort') === 'newest' ? 'newest' as const : 'name' as const } catch { return 'name' as const }
  })(),
  setLoraPickerSort: (sort) => {
    try { localStorage.setItem('maestro_lora_picker_sort', sort) } catch { /* private mode */ }
    set({ loraPickerSort: sort })
  },
  loraAccelerationFilter: (() => {
    try {
      const value = localStorage.getItem('maestro_lora_acceleration_filter')
      return value === 'hide' || value === 'only' ? value : 'all'
    } catch { return 'all' }
  })(),
  setLoraAccelerationFilter: (filter) => {
    const value = filter === 'hide' || filter === 'only' ? filter : 'all'
    try { localStorage.setItem('maestro_lora_acceleration_filter', value) } catch { /* private mode */ }
    set({ loraAccelerationFilter: value })
  },

  outputs: [],
  outputsCursor: null,
  outputsTotal: 0,
  directorGalleryGroups: {},
  setDirectorGalleryGroupExpanded: async (parent, expanded, refresh = false) => {
    const directorGroup = parent.director_group
    if (!directorGroup) return
    const initial = get()
    const workspace = parent.workspace || initial.activeWorkspace
    const pipelineId = directorGroup.pipeline_id
    const key = directorGalleryGroupKey(workspace, pipelineId)
    const parentId = outputIdentity(parent)
    const parentIsCurrent = (state: AppState) => state.outputs.some(output => (
      outputIdentity(output) === parentId
      && output.director_group?.pipeline_id === pipelineId
      && (output.workspace || state.activeWorkspace) === workspace
    ))
    if (!parentIsCurrent(initial)) return

    const rowsBefore = initial.filteredOutputs()
    const selectedBefore = rowsBefore[initial.selectedOutput]
    const selectedId = selectedBefore ? outputIdentity(selectedBefore) : null
    const selectedChildOfGroup = !!selectedBefore
      && selectedBefore.director_pipeline_id === pipelineId
      && (selectedBefore.workspace || initial.activeWorkspace) === workspace
    const currentGroup = initial.directorGalleryGroups[key] || {
      pipelineId, workspace, expanded: false, loading: false, loaded: false,
      clips: [], error: null,
    }

    if (!expanded && !refresh) {
      set({ directorGalleryGroups: {
        ...initial.directorGalleryGroups,
        [key]: { ...currentGroup, expanded: false },
      } })
      preserveGallerySelection(get, selectedId, selectedChildOfGroup ? parentId : undefined)
      return
    }

    set({ directorGalleryGroups: {
      ...get().directorGalleryGroups,
      [key]: { ...currentGroup, pipelineId, workspace, expanded, error: refresh ? null : currentGroup.error },
    } })
    preserveGallerySelection(get, selectedId)
    const afterToggle = get().directorGalleryGroups[key]
    if (!refresh && (afterToggle?.loaded || afterToggle?.loading)) return

    const requestToken = (_directorGalleryRequestTokens.get(key) || 0) + 1
    _directorGalleryRequestTokens.set(key, requestToken)
    const scopeRevision = _galleryRevision
    const queryKey = JSON.stringify(galleryQuery(get()))
    set({ directorGalleryGroups: {
      ...get().directorGalleryGroups,
      [key]: {
        ...(get().directorGalleryGroups[key] || currentGroup),
        loading: true,
        error: null,
      },
    } })

    try {
      const clips = (await api.fetchDirectorPipelineClips(pipelineId, workspace)).map(galleryOutput)
      const current = get()
      const requestIsCurrent = _directorGalleryRequestTokens.get(key) === requestToken
      if (!requestIsCurrent) return
      if (scopeRevision !== _galleryRevision
        || JSON.stringify(galleryQuery(current)) !== queryKey
        || !parentIsCurrent(current)) {
        const latest = current.directorGalleryGroups[key]
        if (latest) set({ directorGalleryGroups: {
          ...current.directorGalleryGroups,
          [key]: {
            ...latest,
            loading: false,
            loaded: false,
            error: 'The gallery scope changed while these clips were loading. Retry to load them.',
          },
        } })
        return
      }

      const rowsBeforeResult = current.filteredOutputs()
      const selectedBeforeResult = rowsBeforeResult[current.selectedOutput]
      const selectedResultId = selectedBeforeResult ? outputIdentity(selectedBeforeResult) : null
      const selectedResultChild = !!selectedBeforeResult
        && selectedBeforeResult.director_pipeline_id === pipelineId
        && (selectedBeforeResult.workspace || current.activeWorkspace) === workspace
      const latest = current.directorGalleryGroups[key] || currentGroup
      set({ directorGalleryGroups: {
        ...current.directorGalleryGroups,
        [key]: { ...latest, loading: false, loaded: true, clips, error: null },
      } })
      preserveGallerySelection(get, selectedResultId, selectedResultChild ? parentId : undefined)
    } catch (error) {
      if (_directorGalleryRequestTokens.get(key) !== requestToken) return
      const current = get()
      const latest = current.directorGalleryGroups[key]
      if (!latest) return
      set({ directorGalleryGroups: {
        ...current.directorGalleryGroups,
        [key]: {
          ...latest,
          loading: false,
          error: error instanceof Error ? error.message : String(error),
        },
      } })
    }
  },
  refreshDirectorGalleryGroups: async (pipelineId) => {
    const groups = Object.values(get().directorGalleryGroups).filter(group => group.pipelineId === pipelineId)
    const parents = groups.map(group => get().outputs.find(output => (
      output.director_group?.pipeline_id === pipelineId
      && (output.workspace || get().activeWorkspace) === group.workspace
    ))).filter((parent): parent is OutputFile => !!parent)
    await Promise.all(parents.map(parent => {
      const state = get().directorGalleryGroups[directorGalleryGroupKey(parent.workspace || get().activeWorkspace, pipelineId)]
      return get().setDirectorGalleryGroupExpanded(parent, state?.expanded ?? false, true)
    }))
  },
  setGalleryOutputFavorite: (name, workspace, favorite) => {
    const origin = workspace || get().activeWorkspace
    set(state => ({
      outputs: state.outputs.map(output => output.name === name
        && (output.workspace || state.activeWorkspace) === origin
        ? { ...output, favorite } : output),
      directorGalleryGroups: Object.fromEntries(Object.entries(state.directorGalleryGroups).map(([key, group]) => [
        key,
        group.clips.some(clip => clip.name === name && (clip.workspace || group.workspace) === origin)
          ? { ...group, clips: group.clips.map(clip => clip.name === name && (clip.workspace || group.workspace) === origin
            ? { ...clip, favorite } : clip) }
          : group,
      ])),
    }))
  },
  removeOutputFromGallery: (output, preferredIndex) => {
    const before = get()
    const rowsBefore = before.filteredOutputs()
    const selected = rowsBefore[before.selectedOutput]
    const selectedId = selected ? outputIdentity(selected) : null
    const outputIndex = preferredIndex ?? rowsBefore.findIndex(item => outputIdentity(item) === outputIdentity(output))
    const isRawOutput = before.outputs.some(item => outputIdentity(item) === outputIdentity(output))
    const removedTake = removeDirectorGalleryTake(before.directorGalleryGroups, output)
    let outputs = isRawOutput
      ? before.outputs.filter(item => outputIdentity(item) !== outputIdentity(output))
      : before.outputs
    if (removedTake.wasCached && output.director_pipeline_id) {
      outputs = outputs.map(item => (
        item.director_group?.pipeline_id === output.director_pipeline_id
        && (item.workspace || before.activeWorkspace) === (output.workspace || before.activeWorkspace)
      ) ? {
        ...item,
        director_group: {
          ...item.director_group!,
          clip_count: Math.max(0, item.director_group!.clip_count - 1),
        },
      } : item)
    }
    set({
      outputs,
      directorGalleryGroups: removedTake.groups,
      ...(isRawOutput ? { outputsTotal: Math.max(0, before.outputsTotal - 1) } : {}),
    })
    const rowsAfter = get().filteredOutputs()
    const selectedIndex = selectedId
      ? rowsAfter.findIndex(item => outputIdentity(item) === selectedId)
      : -1
    const fallbackIndex = Math.min(Math.max(0, outputIndex), Math.max(0, rowsAfter.length - 1))
    const nextIndex = selectedIndex >= 0 ? selectedIndex : fallbackIndex
    if (rowsAfter[nextIndex]) {
      if (nextIndex !== before.selectedOutput || selectedId === outputIdentity(output)) {
        get().setSelectedOutput(nextIndex)
      }
    } else {
      ++_galleryMetadataRevision
      set({ selectedOutput: 0, selectedOutputMeta: null, metadataLoading: false })
    }
  },
  selectedOutput: 0,
  setSelectedOutput: (i) => {
    set({ selectedOutput: i })
    const outputs = get().filteredOutputs()
    const output = outputs[i]
    if (output) {
      get().loadOutputMetadata(output.name, output.workspace)
    } else {
      ++_galleryMetadataRevision
      set({ selectedOutputMeta: null })
    }
  },
  mediaFilter: 'all',
  outputSearchQuery: '',
  setMediaFilter: (f) => {
    set({ mediaFilter: f, selectedOutput: 0, selectedOutputMeta: null })
    void get().loadOutputs()
  },
  setOutputSearchQuery: (q) => {
    set({ outputSearchQuery: q, selectedOutput: 0, selectedOutputMeta: null })
    void get().loadOutputs()
  },
  filteredOutputs: () => {
    const { outputs, mediaFilter } = get()
    return computeDirectorGalleryOutputs(computeFilteredOutputs(outputs, mediaFilter), get().directorGalleryGroups)
  },

  outputsLoading: false,
  galleryInitializing: true,
  loadOutputs: async () => {
    const revision = ++_galleryRevision
    ++_galleryMetadataRevision
    const options = galleryQuery(get())
    set({ outputsLoading: true, selectedOutputMeta: null })
    try {
      const result = await api.fetchOutputs(100, 0, options)
      if (revision !== _galleryRevision || JSON.stringify(options) !== JSON.stringify(galleryQuery(get()))) return
      const outputs = result.outputs.map(galleryOutput)
      set({ outputs, outputsTotal: result.total, outputsCursor: result.next_cursor || null,
            selectedOutput: 0, selectedOutputMeta: null, outputsLoading: false })
      if (outputs[0]) void get().loadOutputMetadata(outputs[0].name, outputs[0].workspace)
    } catch (e) {
      console.error('Failed to load outputs:', e)
    } finally {
      if (revision === _galleryRevision) set({ outputsLoading: false })
    }
  },

  loadMoreOutputs: async () => {
    const state = get()
    if (_galleryMorePending || state.outputsLoading || state.outputs.length >= state.outputsTotal) return
    const revision = _galleryRevision
    const options = galleryQuery(state)
    _galleryMorePending = true
    try {
      const result = await api.fetchOutputs(100, state.outputsCursor ? 0 : state.outputs.length,
        { ...options, cursor: state.outputsCursor || undefined })
      if (revision !== _galleryRevision || JSON.stringify(options) !== JSON.stringify(galleryQuery(get()))) return
      const current = get().outputs
      const identities = new Set(current.map(outputIdentity))
      const more = result.outputs.map(galleryOutput).filter(o => !identities.has(outputIdentity(o)))
      set({ outputs: [...current, ...more], outputsTotal: result.total, outputsCursor: result.next_cursor || null })
    } catch (e) {
      console.error('Failed to load more outputs:', e)
    } finally {
      _galleryMorePending = false
    }
  },

  refreshOutputs: async () => {
    const request = ++_galleryRefreshRequest
    const revision = _galleryRevision
    const options = galleryQuery(get())
    try {
      const result = await api.fetchOutputs(100, 0, options)
      if (revision !== _galleryRevision || JSON.stringify(options) !== JSON.stringify(galleryQuery(get()))) return
      if (request < _galleryRefreshApplied) return
      _galleryRefreshApplied = request
      const fresh = result.outputs.map(galleryOutput)
      const state = get()
      const current = state.outputs
      const selected = state.filteredOutputs()[state.selectedOutput]
      // The API page is the authoritative head; an item missing from current
      // may be an older record just surfaced by a running-job refresh.
      const freshIds = new Set(fresh.map(outputIdentity))
      const boundary = fresh[fresh.length - 1]
      const retainedTail = result.next_cursor && boundary
        ? current.filter(output => !freshIds.has(outputIdentity(output)) && galleryOutputIsOlder(output, boundary))
        : []
      const merged = [...fresh, ...retainedTail]
      const filteredMerged = computeDirectorGalleryOutputs(
        computeFilteredOutputs(merged, state.mediaFilter),
        state.directorGalleryGroups,
      )
      const selectedIndex = selected
        ? filteredMerged.findIndex(output => outputIdentity(output) === outputIdentity(selected))
        : -1
      const selectedRemoved = selectedIndex < 0
      const nextCursor = retainedTail.length > 0
        ? state.outputsCursor
        : result.next_cursor || null
      if (selectedRemoved) ++_galleryMetadataRevision
      set({
        outputs: merged,
        outputsTotal: result.total,
        outputsCursor: nextCursor,
        selectedOutput: selectedRemoved ? 0 : selectedIndex,
        ...(selectedRemoved ? { selectedOutputMeta: null, metadataLoading: false } : {}),
      })
      // A rerun or another client can add a take without changing the parent
      // identity. Refresh only loaded, idle caches whose authoritative file
      // count has changed; regular gallery polling then stays inexpensive.
      const staleGroups = merged.flatMap(parent => {
        const directorGroup = parent.director_group
        if (!directorGroup) return []
        const key = directorGalleryGroupKey(parent.workspace || get().activeWorkspace, directorGroup.pipeline_id)
        const cached = get().directorGalleryGroups[key]
        return cached?.loaded && !cached.loading && cached.clips.length !== directorGroup.clip_count
          ? [{ parent, expanded: cached.expanded }]
          : []
      })
      for (const { parent, expanded } of staleGroups) {
        void get().setDirectorGalleryGroupExpanded(parent, expanded, true)
      }
    } catch {
      // A transient disconnect must not clear the current library.
    }
  },

  toggleFavorite: async (name, workspace) => {
    const origin = workspace || get().activeWorkspace
    try {
      const result = await api.toggleFavorite(name, origin)
      get().setGalleryOutputFavorite(name, origin, result.favorite)
    } catch (e) {
      console.error('Failed to toggle favorite:', e)
    }
  },

  // Output metadata
  selectedOutputMeta: null,
  metadataLoading: false,

  loadOutputMetadata: async (name, workspace) => {
    const revision = ++_galleryMetadataRevision
    set({ metadataLoading: true, selectedOutputMeta: null })
    try {
      const meta = await api.fetchOutputMetadata(name, workspace)
      if (revision !== _galleryMetadataRevision) return
      set({ selectedOutputMeta: meta, metadataLoading: false })
    } catch (e) {
      // Diagnostic: surface metadata-fetch failures (the usual cause of a
      // "Load Settings does nothing" report on slow/VPN links) instead of
      // swallowing them silently.
      console.error('[LoadSettings] fetchOutputMetadata FAILED for', name, '-', e)
      if (revision !== _galleryMetadataRevision) return
      set({ selectedOutputMeta: null, metadataLoading: false })
    }
  },

  loadSettingsFromOutput: async () => {
    const restoreEnhancementRevision = get().enhanceOnGenerationRevision
    // Metadata is normally fetched in the background when an output is selected.
    // On a slow/high-latency link (e.g. the user is remote over VPN) that fetch
    // may not have landed — or may have failed — by the time "Load Settings" is
    // clicked, leaving selectedOutputMeta null and this a silent no-op. Re-fetch
    // on demand so the click is self-healing regardless of the background state.
    let selectedOutputMeta = get().selectedOutputMeta
    console.log('[LoadSettings] clicked — meta present:', !!selectedOutputMeta?.params,
                '| metadataLoading:', get().metadataLoading, '| selectedOutput idx:', get().selectedOutput)
    if (!selectedOutputMeta?.params && !selectedOutputMeta?.director_clip_settings_error) {
      const pendingOutput = get().filteredOutputs()[get().selectedOutput]
      console.log('[LoadSettings] no meta yet — on-demand fetch for:', pendingOutput?.name ?? '(no output at index)')
      if (pendingOutput) {
        await get().loadOutputMetadata(pendingOutput.name, pendingOutput.workspace)
        selectedOutputMeta = get().selectedOutputMeta
        console.log('[LoadSettings] after on-demand fetch — params present:', !!selectedOutputMeta?.params,
                    '| source:', selectedOutputMeta?.source)
      }
    }
    const directorClipIndexValue = selectedOutputMeta?.director_clip_index
    const hasDirectorClipIndex = directorClipIndexValue != null
    const pipelineId = selectedOutputMeta?.director_pipeline_id
    const directorClipIndex = typeof directorClipIndexValue === 'number'
      && Number.isInteger(directorClipIndexValue)
      && directorClipIndexValue >= 0
      ? directorClipIndexValue
      : null
    const isDirectorClip = selectedOutputMeta?.director_artifact_kind === 'clip'
      || (!!pipelineId && hasDirectorClipIndex)
    const reportDirectorClipRestoreError = (message: string) => {
      const output = get().filteredOutputs()[get().selectedOutput]
      announceMaestroEvent({
        key: `director-clip-settings:${pipelineId || output?.name || 'unknown'}:${String(directorClipIndexValue ?? 'missing')}:${Date.now()}`,
        category: 'failure',
        title: 'Clip settings could not be restored',
        body: message,
        system: false,
        sound: false,
      })
    }
    if (selectedOutputMeta?.director_clip_settings_error) {
      reportDirectorClipRestoreError(selectedOutputMeta.director_clip_settings_error)
      return
    }
    if (selectedOutputMeta?.director_artifact_kind === 'joined') {
      if (!pipelineId) {
        reportDirectorClipRestoreError('The joined Director project could not be identified.')
        return
      }
      await get().loadDirectorFromPipeline(pipelineId)
      return
    }
    if (hasDirectorClipIndex && directorClipIndex == null
      && (pipelineId || selectedOutputMeta?.director_artifact_kind === 'clip')) {
      reportDirectorClipRestoreError('The saved clip index is invalid, so its settings cannot be restored safely.')
      return
    }
    if (selectedOutputMeta?.director_artifact_kind === 'clip' && directorClipIndex == null) {
      reportDirectorClipRestoreError('The saved clip index is missing, so its settings cannot be restored safely.')
      return
    }
    if (pipelineId && !hasDirectorClipIndex) {
      await get().loadDirectorFromPipeline(pipelineId)
      return
    }
    if (!selectedOutputMeta?.params) {
      if (isDirectorClip) {
        reportDirectorClipRestoreError('This Director clip has no safe settings recipe to restore.')
        return
      }
      console.warn('[LoadSettings] ABORT — no params available after fetch attempt; button is a no-op')
      return
    }
    const { models } = get()
    const p = selectedOutputMeta.params as Record<string, unknown>
    const uploadFilenames = selectedOutputMeta.upload_filenames as Record<string, string | string[]> | undefined
    const directorClipAssetUrls = selectedOutputMeta.director_clip_asset_urls
    if (isDirectorClip && (
      Number(p.multi_prompts_gen_type) === 3
      || Array.isArray(p.image_start)
      || Array.isArray(p.image_end)
      || Array.isArray(p.per_clip_frames)
      || Array.isArray(p.per_clip_keyframes)
      || (typeof p.prompt === 'string' && p.prompt.includes('---CLIP_BOUNDARY---'))
    )) {
      reportDirectorClipRestoreError('This clip still has a multi-clip recipe and cannot be restored individually.')
      return
    }
    const selectedOutputForRestore = get().filteredOutputs()[get().selectedOutput]
    const restoreWorkspace = selectedOutputForRestore?.workspace
      || (typeof p.workspace === 'string' ? p.workspace : undefined)
    const directorAssetPath = (value: unknown): string => {
      if (typeof value !== 'string') return ''
      const normalized = value.trim().replace(/\\/g, '/')
      if (!normalized || /^(?:[a-z]:\/|\/)/i.test(normalized)) return ''
      if (normalized.split('/').some(part => part === '..')) return ''
      return normalized
    }
    const directorAssetUrl = (
      value: unknown,
      fallback?: string,
      assetKey?: string,
      assetIndex = 0,
    ): string => {
      const mapped = assetKey ? directorClipAssetUrls?.[assetKey] : undefined
      const mappedUrl = Array.isArray(mapped) ? mapped[assetIndex] : mapped
      if (typeof mappedUrl === 'string' && mappedUrl.trim()) return mappedUrl.trim()
      if (typeof value === 'string' && /^(?:https?:|blob:)/i.test(value.trim())) {
        return value.trim()
      }
      const path = directorAssetPath(value) || directorAssetPath(fallback) || ''
      return path ? api.getFileUrl(path, restoreWorkspace) : ''
    }
    console.log('[LoadSettings] applying settings — model_type:', p.model_type, '| param keys:', Object.keys(p).length)

    // Editor exports have their own durable project document instead of a
    // model recipe. Reopen that project directly; treating `editor` as a
    // generation model used to dump the export into Studio Frames and lose
    // the whole timeline.
    if (p.model_type === 'editor' && typeof p.editor_project_id === 'string') {
      const workspace = typeof p.editor_workspace === 'string' && p.editor_workspace
        ? p.editor_workspace
        : get().activeWorkspace
      set({ sidebarMode: 'editor' })
      const { useEditorStore } = await import('../editor/useEditorStore')
      const editor = useEditorStore.getState()
      if (editor.workspace !== workspace) await editor.initialize(workspace)
      await useEditorStore.getState().loadProject(p.editor_project_id)
      return
    }

    // Mixer is an ffmpeg workflow and deliberately has no selectable model.
    // Its sidecar carries the complete track recipe, so restore it before the
    // normal model lookup (which would reject the virtual audio_mixer id).
    if (
      p._audio_sub_mode === 'mixer'
      || (p.model_type === 'audio_mixer' && Array.isArray(p.audio_mixer_tracks))
    ) {
      set(s => ({
        sidebarMode: 'studio',
        generationMode: 'audio',
        audioSubMode: 'mixer',
        params: {
          ...s.params,
          model_type: '',
          prompt: '',
          _audio_sub_mode: 'mixer',
          audio_mixer_tracks: Array.isArray(p.audio_mixer_tracks)
            ? (p.audio_mixer_tracks as NonNullable<GenerateParams['audio_mixer_tracks']>)
                .map(track => ({ ...track }))
            : [],
        },
      }))
      return
    }

    // Standalone finishing sidecars intentionally use the virtual
    // `post_processing` model id. Restore them into the new grouped Studio
    // hierarchy rather than asking model discovery to resolve that id. Older
    // sidecars only carry edit_sub_mode; newer ones also carry top-level tool.
    const restoredTool = selectedOutputMeta.tool === 'media_flow' ? 'upscale' : (
      selectedOutputMeta.tool === 'upscale'
      || selectedOutputMeta.tool === 'film_grain'
      || selectedOutputMeta.tool === 'revoice'
        ? selectedOutputMeta.tool
        : p.edit_sub_mode === 'upscale'
          || p.edit_sub_mode === 'film_grain'
          || p.edit_sub_mode === 'revoice'
          ? p.edit_sub_mode
          : null
    ) as 'upscale' | 'film_grain' | 'revoice' | null
    if (restoredTool) {
      const selectedOutput = get().filteredOutputs()[get().selectedOutput]
      const recordedSource = String(selectedOutputMeta.tool_source || '').trim()
      const sourceName = (
        recordedSource.replace(/\\/g, '/').split('/').pop()
        || selectedOutput?.name
        || ''
      )
      const sourceUrl = sourceName
        ? api.getFileUrl(sourceName)
        : selectedOutput?.url || null
      const restoredUpscaleMedia = selectedOutputMeta.tool_media_type === 'image'
        ? 'image'
        : 'video'
      const restoredRevoiceRefs = Array.isArray(p.voice_ref_paths)
        ? (p.voice_ref_paths as unknown[])
            .map(value => String(value || '').trim())
            .filter(Boolean)
            .slice(0, 2)
            .map(path => ({
              path,
              filename: path.replace(/\\/g, '/').split('/').pop() || path,
            }))
        : []
      set(restoredTool === 'upscale'
        ? {
            sidebarMode: 'studio',
            generationMode: 'tools',
            toolsTool: 'upscale',
            toolsUpscaleMedia: restoredUpscaleMedia,
            ...(restoredUpscaleMedia === 'image'
              ? { studioImageWorkflow: 'upscale' as StudioImageWorkflow }
              : { studioVideoWorkflow: 'upscale' as StudioVideoWorkflow }),
            toolsSourcePath: String(p.media_path || sourceName) || null,
            toolsSourceName: sourceName || null,
            toolsSourceUrl: sourceUrl,
            toolsUpscaleMethod: String(p.method ?? p.spatial_upsampling ?? 'flashvsr2'),
            params: { ...get().params, temporal_upsampling: String(p.temporal_upsampling || ''),
              custom_settings: { ...get().params.custom_settings,
                dlss_intensity: Number(p.dlss_intensity ?? 1), dlss_depth: String(p.dlss_depth ?? 'half'),
                dlss_motion: String(p.dlss_motion ?? 'original') } },
          }
        : restoredTool === 'film_grain'
          ? {
              sidebarMode: 'studio',
              generationMode: 'tools',
              toolsTool: 'film_grain',
              toolsUpscaleMedia: 'video',
              studioVideoWorkflow: 'film_grain' as StudioVideoWorkflow,
              toolsSourcePath: sourceName || null,
              toolsSourceName: sourceName || null,
              toolsSourceUrl: sourceUrl,
              filmGrainIntensity: Number(p.intensity ?? p.film_grain_intensity ?? 0.15),
              filmGrainSaturation: Number(p.saturation ?? p.film_grain_saturation ?? 0.5),
            }
          : {
              sidebarMode: 'studio',
              generationMode: 'tools',
              toolsTool: 'revoice',
              audioSubMode: 'revoice',
              toolsSourcePath: sourceName || null,
              toolsSourceName: sourceName || null,
              toolsSourceUrl: sourceUrl,
              toolsRevoiceMode: p.mode === 'two' ? 'two' : 'single',
              toolsRevoiceRefs: [
                restoredRevoiceRefs[0] || null,
                restoredRevoiceRefs[1] || null,
              ],
            })
      return
    }

    let modelType = (p.model_type as string) || ''
    if (!modelType) return

    // Migrate Recast sidecars made before the dedicated model existed. Those
    // jobs used the general I2V Fast accelerator with replacement conditioning;
    // loading them now should reproduce the corrected native-replacement recipe.
    const migratedLegacyRecast = p.edit_sub_mode === 'recast'
      && modelType === 'scail2_14B_fast'
      && models.some(m => m.model_type === 'scail2_14B_recast_fast')
    if (migratedLegacyRecast) modelType = 'scail2_14B_recast_fast'

    // SFX generations swap the virtual MMAudio model for a video carrier
    // at submit, so the sidecar records the carrier. Restore the virtual
    // id — resubmitting re-swaps it, and mode/sub-tab detection below
    // classifies it as audio/sfx instead of video.
    const sfxVirtual = p._sfx_virtual_model as string | undefined
    if ((p._audio_sub_mode === 'sfx' || p.sfx_mode) && sfxVirtual && models.some(m => m.model_type === sfxVirtual)) {
      modelType = sfxVirtual
    }

    // Per-sub-mode isolation: pencil-load may jump the sidebar to another
    // video sub-mode (or clobber the current one) by writing params
    // wholesale. Stash the active sub-mode's working set first so
    // in-progress work (e.g. a Frames setup) survives loading an Extend
    // clip's settings — switching back restores it.
    {
      const cur = get()
      if (cur.generationMode === 'video') {
        set({
          videoSubModeStash: {
            ...cur.videoSubModeStash,
            [(cur.params.image_mode as number) ?? 0]: captureVideoSubModeStash(cur),
          },
        })
      }
    }

    // Determine generation mode from model (respects per-model avatar overrides)
    const model = models.find(m => m.model_type === modelType)
    const restoredModelMode = model
      ? getModelMode(modelType, model.family)
      : null
    if (model) {
      const mode = restoredModelMode!
      set({ sidebarMode: 'studio', generationMode: mode })
      // Audio outputs restore the SUB-TAB too (Speech / Music / SFX) —
      // previously the pencil landed on the Audio tab but left whatever
      // sub-tab was last open. Newer sidecars record _audio_sub_mode;
      // older ones fall back to classifying the model. Direct set, NOT
      // setAudioSubMode — that would call selectModel and clobber the
      // params restored below.
      if (mode === 'audio') {
        const recordedSub = p._audio_sub_mode as import('../types').AudioSubMode | undefined
        const inferredSub: import('../types').AudioSubMode =
          sfxModelTypes.has(modelType) || p.sfx_mode ? 'sfx'
          : isMusicModelType(modelType) ? 'music'
          : 'speech'
        const subMode = (recordedSub === 'speech' || recordedSub === 'music' || recordedSub === 'sfx')
          ? recordedSub : inferredSub
        const restoredLyrics = (p._tts_original_prompt as string) || (p.prompt as string) || ''
        set(s => ({
          audioSubMode: subMode,
          selectedModelPerAudioSubMode: { ...s.selectedModelPerAudioSubMode, [subMode]: modelType },
          // Music: restore the song-writer inputs alongside the fields.
          // Older sidecars lack _music_description — clear rather than
          // leave a stale description that didn't produce this song
          // (instrumental still infers from the lyrics sentinel).
          ...(subMode === 'music' ? {
            musicDescription: (p._music_description as string) || '',
            musicInstrumental: !!p._music_instrumental
              || (p.custom_settings as Record<string, unknown> | undefined)?.instrumental === true
              || restoredLyrics.trim().toLowerCase() === '[instrumental]',
          } : {}),
        }))
      }
    }

    // Load model capabilities BEFORE applying the restored params.
    // loadModelOptions merges model-default steps/guidance into params when
    // its fetch resolves; it used to be fired at the END of this restore,
    // so the defaults landed after the sidecar values and silently reverted
    // num_inference_steps / guidance_scale on every pencil click. Awaiting
    // it here means defaults land first and the restored values win — and
    // modelOptions matches the restored model before rerollGeneration
    // submits (stale capabilities used to strip stg_scale/perturbation_*
    // from the request, which then poisoned the next sidecar with zeros).
    // (Virtual SFX models have no LoRAs/options endpoints — same guard
    // as boot.)
    if (!sfxModelTypes.has(modelType)) {
      get().loadLoras(modelType)
      await get().loadModelOptions(modelType)
    }
    const restoredModelOptions = get().modelOptions?.model_type === modelType
      ? get().modelOptions
      : null
    const restoredIsH3 = String(
      restoredModelOptions?.architecture || modelType,
    ).startsWith('minimax_h3')
    const restoredPikaFlex = restoredModelOptions?.minimax_h3_pika_flex === true

    // Detect I2V: if image_start was used or image_prompt_type contains "S"
    const hadStartImage = isDirectorClip
      ? !!p.image_start
      : !!(p.image_start || (p.image_prompt_type as string || '').includes('S'))
    const hadEndImage = isDirectorClip
      ? !!p.image_end
      : !!(p.image_end || (p.image_prompt_type as string || '').includes('E'))

    const restoredH3WindowPlan = !isDirectorClip && (
      p.h3_window_plan
      && typeof p.h3_window_plan === 'object'
      && Array.isArray((p.h3_window_plan as Record<string, unknown>).windows)
    ) ? p.h3_window_plan as unknown as H3WindowPlan : null
    const restoredH3WindowPrompts = !isDirectorClip && Array.isArray(p.h3_window_prompts)
      ? p.h3_window_prompts
        .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
        .map(item => item.trim())
      : []
    const savedRuntimePrompt = typeof p.prompt === 'string' ? p.prompt.trim() : ''
    const savedSourcePrompt = restoredH3WindowPlan?.source_prompt?.trim() || ''
    const serializedH3Prompt = restoredH3WindowPrompts.join('\n---CLIP_BOUNDARY---\n')
    const restoredH3SourcePrompt = savedSourcePrompt && (
      savedRuntimePrompt === savedSourcePrompt
      || savedRuntimePrompt === serializedH3Prompt
      || (restoredH3WindowPrompts.length === 1
        && savedRuntimePrompt === restoredH3WindowPrompts[0])
    ) ? savedSourcePrompt : ''

    // First / Last sidecars created before the explicit prompt-mode field
    // used minimax_h3_window_storyboard as the UI's Auto/Manual switch.
    // Prefer the explicit field, while keeping those existing clips durable.
    const restoredH3SequencePromptMode: 'auto' | 'creative' | 'adaptive' | 'manual' | undefined = (
      p.minimax_h3_sequence_prompt_mode === 'adaptive' ? 'adaptive' : p.minimax_h3_sequence_prompt_mode === 'manual'
        ? 'manual'
        : p.minimax_h3_sequence_prompt_mode === 'creative'
          ? 'creative'
        : p.minimax_h3_sequence_prompt_mode === 'auto'
          ? 'auto'
          : p.minimax_h3_multi_window === true
            ? (p.minimax_h3_window_storyboard === false ? 'manual' : 'auto')
            : undefined
    )

    const restoredTurboOption = restoredModelOptions?.minimax_h3_turbo
    const restoredTurboPresets = restoredTurboOption?.presets?.length
      ? restoredTurboOption.presets
      : restoredTurboOption
        ? [{
            id: restoredTurboOption.preset_id,
            filename: restoredTurboOption.filename,
          }]
        : []
    const savedTurboPreset = restoredTurboPresets.find(
      preset => preset.id === p.minimax_h3_turbo_preset,
    )
    const savedActivatedLoras = Array.isArray(p.activated_loras)
      ? (p.activated_loras as unknown[]).map(item => String(item))
      : []
    const activeTurboPreset = restoredTurboPresets.find(
      preset => savedActivatedLoras.some(
        filename => filename.replace(/\\/g, '/').split('/').pop()?.toLowerCase()
          === preset.filename.toLowerCase(),
      ),
    )
    const restoredTurboPreset = (
      savedTurboPreset
      || activeTurboPreset
      || restoredTurboPresets.find(
        preset => preset.id === restoredTurboOption?.preset_id,
      )
      || restoredTurboPresets[0]
    )
    const legacyTurboEnabled = (
      p.minimax_h3_turbo_mode == null
      && activeTurboPreset != null
    )
    const savedTextEncoder = p.minimax_h3_text_encoder
    const restoredTextEncoder = (
      savedTextEncoder === 'nvfp4_awq'
      || savedTextEncoder === 'gguf_q2_k'
      || savedTextEncoder === 'gguf_q4_k_m'
      || savedTextEncoder === 'int8'
      || savedTextEncoder === 'bf16'
      || savedTextEncoder === 'distilled_4b'
    ) && restoredModelOptions?.minimax_h3_text_encoder_choices?.some(
      choice => choice.value === savedTextEncoder,
    ) ? savedTextEncoder : undefined
    const restoredLtx25VideoVae = restoredModelOptions?.ltx25_video_vae_choices
      ?.find(choice => choice.value === p.ltx25_video_vae)?.value
    const restoredH3VideoVae = restoredModelOptions?.minimax_h3_video_vae_choices
      ?.find(choice => choice.value === p.minimax_h3_video_vae)?.value

    // TTS restores names before Speaker 1/2 substitution. Edit workflows
    // restore the user's text rather than internal conditioning guidance.
    const originalPrompt = isDirectorClip
      ? (typeof p.prompt === 'string' ? p.prompt : '')
      : (p._tts_original_prompt as string) || (
      p.edit_sub_mode === 'recast' && typeof p.edit_recast_raw_prompt === 'string'
        ? p.edit_recast_raw_prompt as string
        : p.edit_sub_mode === 'outpaint' && typeof p.edit_outpaint_raw_prompt === 'string'
          ? p.edit_outpaint_raw_prompt as string
          : restoredH3SourcePrompt || p.prompt as string
    ) || ''

    // Build params from metadata
    // For image_mode: use 1 (I2V UI toggle) if start image was used, else 0
    const newParams: Partial<GenerateParams> = {
      prompt: originalPrompt,
      _prompt_enhancement: p._prompt_enhancement as GenerateParams['_prompt_enhancement'],
      model_type: modelType,
      resolution: (p.resolution as string) || '1280x720',
      video_length: (p.video_length as number) || 81,
      num_inference_steps: migratedLegacyRecast ? 8 : (p.num_inference_steps as number) || 20,
      guidance_scale: migratedLegacyRecast ? 1 : (p.guidance_scale as number) || 5.0,
      seed: (p.seed as number) ?? -1,
      // Restore the ACTUAL saved output mode (0 = video, 1 = image). The old
      // `hadStartImage ? 1 : 0` was wrong: an I2V *video* clip has a start image
      // but image_mode 0 — inferring 1 from the start image put the UI in image-
      // output mode, so a later T2V (after clearing the start image) emitted a PNG.
      image_mode: (p.image_mode as number) ?? 0,
      negative_prompt: (p.negative_prompt as string) || '',
      repeat_generation: Math.max(1, Math.min(10, Number(p.repeat_generation) || 1)),
      activated_loras: (p.activated_loras as string[]) || [],
      loras_multipliers: (p.loras_multipliers as string) || '',
      // A single-output load must explicitly clear a previously open legacy
      // multi-clip recipe. Leaving this undefined while merging into the
      // store caused an unrelated output to inherit multi_prompts_gen_type=3.
      multi_prompts_gen_type: Number(p.multi_prompts_gen_type) || 0,
      per_clip_frames: !isDirectorClip && Array.isArray(p.per_clip_frames)
        ? (p.per_clip_frames as number[])
        : undefined,
      // Old outputs have no opt-in fields; a pencil restore therefore starts
      // with both transcript behaviors disabled unless a matching video
      // workflow explicitly restores them below.
      source_audio_transcript_in_prompt: false,
      source_audio_transcript_for_enhancement: false,
      minimax_h3_references: Array.isArray(p.minimax_h3_references)
        ? ((p.minimax_h3_references as NonNullable<GenerateParams['minimax_h3_references']>) || [])
          .filter(reference => isDirectorClip || !(
            reference as { _maestro_generated_continuity?: boolean }
          )._maestro_generated_continuity)
          .map((reference, index) => {
            if (!isDirectorClip) return reference
            const uploadedPaths = uploadFilenames?.minimax_h3_references
            const fallbackPath = Array.isArray(uploadedPaths)
              ? uploadedPaths[index]
              : undefined
            const url = directorAssetUrl(
              reference.path,
              fallbackPath,
              'minimax_h3_references',
              index,
            ) || (typeof reference.url === 'string' ? reference.url : '')
            return url && url !== reference.url ? { ...reference, url } : reference
          })
        : undefined,
      minimax_h3_reference_detail: (
        p.minimax_h3_reference_detail === 'ptd768'
          ? 'ptd768'
          : (p.minimax_h3_reference_detail === 'max'
            ? 'max'
            : (p.minimax_h3_reference_detail === 'match' ? 'match' : undefined))
      ),
      settings_version: p.settings_version as number,
    }
    if (isDirectorClip) newParams.multi_prompts_gen_type = 0

    // Copy optional fields — explicitly clear when absent to prevent stale values leaking
    newParams.sliding_window_size = (p.sliding_window_size as number) ?? undefined
    newParams.sliding_window_overlap = (p.sliding_window_overlap as number) ?? undefined
    newParams.sliding_window_discard_last_frames = (
      p.sliding_window_discard_last_frames as number
    ) ?? undefined
    newParams.sliding_window_memory_override = p.sliding_window_memory_override === true
    newParams.minimax_h3_extended_duration = p.minimax_h3_extended_duration === true
    newParams.guidance_phases = Number.isFinite(Number(p.guidance_phases))
      && Number(p.guidance_phases) > 0
      ? Math.max(1, Math.min(
          restoredModelOptions?.guidance_max_phases || Number(p.guidance_phases),
          Math.round(Number(p.guidance_phases)),
        ))
      : restoredModelOptions?.default_guidance_phases
        ?? 1
    newParams.guidance2_scale = typeof p.guidance2_scale === 'number'
      && Number.isFinite(p.guidance2_scale)
      ? p.guidance2_scale
      : restoredModelOptions?.default_guidance2_scale ?? undefined
    newParams.switch_threshold = typeof p.switch_threshold === 'number'
      && Number.isFinite(p.switch_threshold)
      ? p.switch_threshold
      : restoredModelOptions?.default_switch_threshold ?? undefined
    // The typed manifest owns a restored References drive choice. Its saved
    // WGP guide is derived from that choice and would linger after a role edit.
    const manifestHasDrive = newParams.minimax_h3_references?.some(reference =>
      (reference.type === 'video' && reference.video_audio_role === 'drive')
      || (reference.type === 'audio' && reference.audio_intent === 'drive'))
    newParams.video_prompt_type = (p.video_prompt_type as string) || ''
    newParams.audio_prompt_type = manifestHasDrive ? '' : (p.audio_prompt_type as string) || ''
    newParams.image_prompt_type = (p.image_prompt_type as string) || ''
    newParams.input_video_strength = (p.input_video_strength as number) ?? undefined
    newParams.flow_shift = migratedLegacyRecast ? 1 : (p.flow_shift as number) ?? undefined
    newParams.self_refiner_setting = (p.self_refiner_setting as number) ?? undefined
    newParams.audio_guide = manifestHasDrive ? '' : (p.audio_guide as string) || ''
    newParams.audio_frame_offset = Number.isFinite(Number(p.audio_frame_offset))
      ? Number(p.audio_frame_offset) : undefined
    newParams.audio_scale = (p.audio_scale as number) ?? undefined
    newParams.voice_reference = (p.voice_reference as string) || undefined
    newParams.identity_guidance_scale = (p.identity_guidance_scale as number) ?? undefined
    newParams.audio_guide2 = (p.audio_guide2 as string) || ''
    newParams.speakers_locations = (p.speakers_locations as string) || undefined
    newParams.audio_guide3 = (p.audio_guide3 as string) || ''
    newParams.audio_guide4 = (p.audio_guide4 as string) || ''
    newParams.audio_guide5 = (p.audio_guide5 as string) || ''
    newParams.audio_guide6 = (p.audio_guide6 as string) || ''
    // Style / Music Caption (ACE-Step). Was never copied here, so the
    // pencil restored only the lyrics — clear when absent so a stale
    // caption can't leak into an unrelated restore.
    newParams.alt_prompt = (p.alt_prompt as string) || ''
    newParams.video_guide = (p.video_guide as string) || ''
    newParams._viggle_edited_frame = (p._viggle_edited_frame as string)
      || (p.model_type === 'viggle_animate' && Array.isArray(p.image_refs) ? String(p.image_refs[0] || '') : undefined)
    newParams._viggle_source_seconds = Number(p._viggle_source_seconds) || undefined
    // Restored bounds must be checked against the current file before use.
    newParams._viggle_source_info = undefined
    newParams._viggle_frame_seconds = Number(p._viggle_frame_seconds) || 0
    newParams._viggle_trim_start = p.model_type === 'viggle_animate' && p._viggle_trim_start != null
      ? Number(p._viggle_trim_start) : undefined
    newParams._viggle_trim_end = p.model_type === 'viggle_animate' && p._viggle_trim_end != null
      ? Number(p._viggle_trim_end) : undefined
    newParams.viggle_character = p.model_type === 'viggle_animate' && p.viggle_character && typeof p.viggle_character === 'object'
      ? p.viggle_character as import('../types').ViggleCharacterOptions : undefined
    newParams._viggle_prepared = newParams.viggle_character && p._viggle_prepared && typeof p._viggle_prepared === 'object'
      ? p._viggle_prepared as import('../types').VigglePreparedFrame : undefined
    newParams._viggle_prepare_only = undefined
    newParams.video_mask = (p.video_mask as string) || ''
    newParams.image_guide = (p.image_guide as string) || ''
    newParams.image_mask = (p.image_mask as string) || ''
    newParams.denoising_strength = (p.denoising_strength as number) ?? undefined
    newParams.masking_strength = (p.masking_strength as number) ?? undefined
    newParams.minimax_h3_control_visual_mode = (
      p.minimax_h3_control_visual_mode === 'prompt'
      || p.minimax_h3_control_visual_mode === 'whole'
      || p.minimax_h3_control_visual_mode === 'inside'
      || p.minimax_h3_control_visual_mode === 'outside'
    ) ? p.minimax_h3_control_visual_mode : (
      String(p.video_prompt_type || '').includes('A')
        ? (String(p.video_prompt_type || '').includes('N') ? 'outside' : 'inside')
        : Number(p.denoising_strength ?? 1) < 1
          ? 'whole'
          : 'prompt'
    )
    newParams.image_refs = Array.isArray(p.image_refs) ? (p.image_refs as string[]) : []
    newParams.viggle_remake_frame_times = Array.isArray(p.viggle_remake_frame_times)
      ? (p.viggle_remake_frame_times as number[]).map(Number).filter(Number.isFinite)
      : undefined
    newParams.viggle_trim_start = p.viggle_trim_start != null && Number.isFinite(Number(p.viggle_trim_start))
      ? Number(p.viggle_trim_start) : undefined
    newParams.viggle_trim_end = p.viggle_trim_end != null && Number.isFinite(Number(p.viggle_trim_end))
      ? Number(p.viggle_trim_end) : undefined
    newParams.frames_positions = (p.frames_positions as string) || ''
    newParams.injection_strength = (p.injection_strength as number) ?? undefined
    newParams.remove_background_images_ref = (p.remove_background_images_ref as number) ?? 0
    newParams.video_source = (p.video_source as string) || undefined
    newParams.video_guide_outpainting = (p.video_guide_outpainting as string) || undefined
    newParams.duration_seconds = (p.duration_seconds as number) ?? undefined
    Object.assign(newParams, speechWriterPreferences(p as Partial<GenerateParams>))
    newParams.pause_seconds = (p.pause_seconds as number) ?? undefined
    newParams.tts_dynaudnorm = (p.tts_dynaudnorm as boolean) ?? undefined
    newParams.tts_comp_threshold = (p.tts_comp_threshold as number) ?? undefined
    newParams.tts_comp_attack = (p.tts_comp_attack as number) ?? undefined
    newParams.tts_comp_release = (p.tts_comp_release as number) ?? undefined
    newParams.tts_comp_makeup = (p.tts_comp_makeup as number) ?? undefined
    newParams.tts_voice_count = (p.tts_voice_count as number) ?? undefined
    newParams.voice_clone_enabled = p.voice_clone_enabled === true
    newParams.face_refiner = p.face_refiner && typeof p.face_refiner === 'object'
      ? p.face_refiner as import('../types').FaceRefinerOptions : undefined
    newParams.voice_clone_mode = p.voice_clone_mode === 'two' ? 'two' : 'single'
    newParams.voice_clone_refs = Array.isArray(p.voice_clone_refs)
      ? (p.voice_clone_refs as unknown[])
          .map(value => String(value || '').trim())
          .filter(Boolean)
      : []
    newParams.MMAudio_setting = (p.MMAudio_setting as number) ?? undefined
    newParams.MMAudio_prompt = (p.MMAudio_prompt as string) || undefined
    newParams.MMAudio_neg_prompt = (p.MMAudio_neg_prompt as string) || undefined
    newParams._audio_sub_mode = (
      p._audio_sub_mode === 'speech'
      || p._audio_sub_mode === 'music'
      || p._audio_sub_mode === 'sfx'
    ) ? p._audio_sub_mode : undefined
    const savedDurationPlanningMode = (
      p._duration_planning_mode === 'duration'
      || p._duration_planning_mode === 'windows'
      || p._duration_planning_mode === 'auto'
    ) ? p._duration_planning_mode : null
    const recordedVideoFrames = Number(p.video_length)
    const recordedVideoSeconds = Number(p.duration_seconds ?? p._duration_seconds)
    const hasRecordedVideoTiming = (restoredModelMode === 'video' || restoredModelMode === 'avatar')
      && ((Number.isFinite(recordedVideoFrames) && recordedVideoFrames > 0)
        || (Number.isFinite(recordedVideoSeconds) && recordedVideoSeconds > 0))
    // API/MCP sidecars do not include Maestro's private UI planning flag.
    // When they carry a concrete video timeline, restore that recorded target
    // instead of applying prompt Auto to an already generated clip. Explicit
    // Auto and Window selections remain authoritative when they were saved.
    newParams._duration_planning_mode = isDirectorClip ? 'duration' : (
      savedDurationPlanningMode ?? (hasRecordedVideoTiming ? 'duration' : 'auto')
    )

    // Keep advanced model controls that are intentionally loose in the API
    // schema. This list is explicit so disposable runtime paths and private
    // backend bookkeeping never leak back into a new request.
    for (const key of [
      'alt_guidance_scale', 'audio_flow_shift', 'embedded_guidance_scale',
      'force_fps', 'sample_solver', 'top_k', 'top_p',
      'spatial_upsampling_model', 'temporal_upsampling', 'cfg_star_switch', 'apg_switch',
    ]) {
      if (p[key] !== undefined) {
        (newParams as unknown as Record<string, unknown>)[key] = p[key]
      }
    }

    // Progressive 3-stage pipeline settings
    if (p.progressive_pipeline) {
      (newParams as Record<string, unknown>).progressive_pipeline = true;
      (newParams as Record<string, unknown>).progressive_stage1_image_weight = (p.progressive_stage1_image_weight as number) ?? 0.7;
      (newParams as Record<string, unknown>).progressive_stage2_steps = (p.progressive_stage2_steps as number) ?? 8;
      (newParams as Record<string, unknown>).progressive_stage3_steps = (p.progressive_stage3_steps as number) ?? 3;
      (newParams as Record<string, unknown>).progressive_stage2_sigma = (p.progressive_stage2_sigma as number) ?? 1.0;
      (newParams as Record<string, unknown>).progressive_stage3_sigma = (p.progressive_stage3_sigma as number) ?? 0.85;
      (newParams as Record<string, unknown>).progressive_stage3_image_weight = (p.progressive_stage3_image_weight as number) ?? 0.7
    }
    // Single-stage distilled mode — mutually exclusive with progressive above
    if (p.single_stage_pipeline) {
      (newParams as Record<string, unknown>).single_stage_pipeline = true;
      (newParams as Record<string, unknown>).progressive_pipeline = false;
    }
    // Reference two-stage pipeline (10Eros) — restore so re-generating an
    // STG-era sidecar reproduces the pipeline that made it.
    (newParams as Record<string, unknown>).reference_pipeline = (p.reference_pipeline as boolean) ?? undefined;

    // Advanced pipeline settings
    (newParams as Record<string, unknown>).stage2_steps = (p.stage2_steps as number) ?? undefined;
    (newParams as Record<string, unknown>).stg_scale = (p.stg_scale as number) ?? undefined;
    // Perturbation config rides along with stg_scale so re-generating an STG
    // run is faithful. Old sidecars (pre-STG-wiring) simply lack these keys.
    (newParams as Record<string, unknown>).perturbation_switch = (p.perturbation_switch as number) ?? undefined;
    (newParams as Record<string, unknown>).perturbation_layers = Array.isArray(p.perturbation_layers) ? (p.perturbation_layers as number[]) : undefined;
    (newParams as Record<string, unknown>).perturbation_start_perc = (p.perturbation_start_perc as number) ?? undefined;
    (newParams as Record<string, unknown>).perturbation_end_perc = (p.perturbation_end_perc as number) ?? undefined;
    (newParams as Record<string, unknown>).cfg_rescale = (p.cfg_rescale as number) ?? undefined;
    (newParams as Record<string, unknown>).modality_scale = (p.modality_scale as number) ?? undefined;
    (newParams as Record<string, unknown>).use_gradient_estimation = (p.use_gradient_estimation as boolean) ?? undefined;
    (newParams as Record<string, unknown>).ge_gamma = (p.ge_gamma as number) ?? undefined;
    (newParams as Record<string, unknown>).ge_alpha = (p.ge_alpha as number) ?? undefined;
    (newParams as Record<string, unknown>).keyframe_conditioning_mode = (p.keyframe_conditioning_mode as string) ?? undefined;
    (newParams as Record<string, unknown>).keyframe_inject_mode = (p.keyframe_inject_mode as string) ?? undefined;
    (newParams as Record<string, unknown>).temperature = (p.temperature as number) ?? undefined;
    (newParams as Record<string, unknown>).audio_guidance_scale = (p.audio_guidance_scale as number) ?? undefined
    // H3 optimization controls are a cohesive saved recipe. Explicit off
    // values matter: undefined would retain the clip selected before this one.
    newParams.override_attention = isDirectorClip && p.override_attention === 'veda'
      ? 'veda'
      : restoredModelOptions && restoredIsH3
      ? normalizeH3Attention(restoredModelOptions, p.override_attention) ?? ''
      : (
          p.override_attention === 'sol'
          || p.override_attention === 'sla'
          || p.override_attention === 'sdpa'
          || p.override_attention === 'sage2'
        ) ? p.override_attention : ''
    newParams.skip_steps_cache_type = (
      p.skip_steps_cache_type === 'first_block' ? 'first_block' : ''
    )
    newParams.skip_steps_multiplier = Number.isFinite(Number(p.skip_steps_multiplier))
      ? Number(p.skip_steps_multiplier)
      : restoredModelOptions?.default_skip_steps_multiplier
    newParams.skip_steps_start_step_perc = Number.isFinite(
      Number(p.skip_steps_start_step_perc),
    )
      ? Math.max(0, Math.min(100, Number(p.skip_steps_start_step_perc)))
      : restoredModelOptions?.default_skip_steps_start_step_perc
    clearPikaFlexCacheSettings(modelType, newParams, restoredModelOptions)
    newParams.minimax_h3_turbo_mode = (
      !isPikaFlexModelType(modelType, restoredModelOptions)
      && (p.minimax_h3_turbo_mode === true || legacyTurboEnabled)
    )
    newParams.minimax_h3_experimental_loras = (
      restoredModelOptions?.experimental_loras_available === true
      && p.minimax_h3_experimental_loras === true
    )
    newParams.minimax_h3_turbo_preset = restoredTurboPreset?.id
    newParams.minimax_h3_text_encoder = restoredTextEncoder
    newParams.minimax_h3_video_vae = restoredH3VideoVae
    newParams.ltx25_video_vae = restoredLtx25VideoVae
    if (restoredModelOptions?.minimax_h3_fused_turbo || restoredModelOptions?.minimax_h3_baked_turbo) {
      const minSteps = Math.max(
        1,
        Math.round(Number(restoredModelOptions.inference_steps_min ?? 4)),
      )
      const maxSteps = Math.max(
        minSteps,
        Math.round(Number(restoredModelOptions.inference_steps_max ?? 12)),
      )
      const restoredSteps = Number(p.num_inference_steps)
      const defaultSteps = Number(
        restoredModelOptions.default_num_inference_steps ?? (restoredModelOptions.minimax_h3_baked_turbo ? 8 : 4),
      )
      newParams.num_inference_steps = Math.max(
        minSteps,
        Math.min(
          maxSteps,
          Math.round(Number.isFinite(restoredSteps) ? restoredSteps : defaultSteps),
        ),
      )
      newParams.guidance_scale = restoredModelOptions.default_guidance_scale ?? 1
      // Keep ordinary H3 adapters and their aligned strengths when restoring
      // fused outputs. The backend validates incompatible acceleration files.
      newParams.minimax_h3_turbo_mode = false
      newParams.minimax_h3_turbo_preset = undefined
      newParams.skip_steps_cache_type = ''
      newParams.override_attention = isDirectorClip && p.override_attention === 'veda'
        ? 'veda'
        : restoredModelOptions.minimax_h3_baked_turbo
        ? p.override_attention === 'sdpa'
          ? 'sdpa'
          : p.override_attention === 'sol' && restoredModelOptions.sol_attention
            && restoredModelOptions.sol_attention_status?.supported ? 'sol' : ''
        : normalizeH3Attention(restoredModelOptions, p.override_attention) ?? 'sla'
    }
    const restoredCustomSettings = (
      p.custom_settings
      && typeof p.custom_settings === 'object'
      && !Array.isArray(p.custom_settings)
    ) ? p.custom_settings as Record<string, unknown> : {}
    const restoredH3LongSequenceSettings = Object.fromEntries(
      [
        'h3_long_sequence_clean_tail',
        'h3_long_sequence_single_frame_after_three',
        'h3_long_sequence_vary_seed',
        'h3_long_sequence_periodic_reset',
        'h3_long_sequence_diagnostics',
      ]
        .filter(key => restoredCustomSettings[key] === true)
        .map(key => [key, true]),
    )
    const restoredH3Settings = {
      ...restoredH3LongSequenceSettings,
      ...(restoredModelOptions?.minimax_h3_reference_compression && restoredCustomSettings.h3_reference_compression === 'on'
        ? { h3_reference_compression: 'on' }
        : {}),
    }
    newParams.custom_settings = Object.keys(restoredH3Settings).length > 0 ? restoredH3Settings : undefined
    if (isKreaIdentityEdit(modelType)) {
      // Older outputs used the neutral defaults. Their recipe must not borrow
      // a newer preference that would silently change a reroll.
      newParams.custom_settings = { ...normalizeKreaIdentitySettings(restoredCustomSettings, hasKreaPlacement(modelType)) }
    }
    if (modelType === 'yue2') {
      // Keep the complete music selection when loading or rerolling a song.
      // Runtime-only LoRA fields are not part of the generic custom-setting UI.
      newParams.custom_settings = Object.fromEntries(
        ['abc', 'artist_id', 'artist_strength', 'artist_loras', 'instrumental']
          .filter(key => restoredCustomSettings[key] !== undefined)
          .map(key => [key, restoredCustomSettings[key]]),
      )
    }
    newParams.minimax_h3_window_storyboard = (p.minimax_h3_window_storyboard as boolean) ?? undefined
    newParams.minimax_h3_multi_window = (p.minimax_h3_multi_window as boolean) ?? undefined
    const legacyLtxLongForm = (
      /^ltx(?:v|2)/i.test(String(p.model_type || ''))
      && Number(p.video_length || 0) > Number(p.sliding_window_size || 0)
    )
    newParams.ltx_multi_window = (p.ltx_multi_window as boolean)
      ?? (legacyLtxLongForm ? true : undefined)
    newParams.ltx_window_prompt_mode = (
      p.ltx_window_prompt_mode === 'manual'
        ? 'manual'
        : p.ltx_window_prompt_mode === 'creative'
          ? 'creative'
        : (p.ltx_window_prompt_mode === 'auto'
            ? 'auto'
            : (legacyLtxLongForm ? 'auto' : undefined))
    )
    newParams.ltx_window_prompts = Array.isArray(p.ltx_window_prompts)
      ? (p.ltx_window_prompts as string[]).filter(item => typeof item === 'string' && item.trim())
      : undefined
    newParams._ltx_original_prompt = (
      typeof p._ltx_original_prompt === 'string'
      && p._ltx_original_prompt.trim()
    ) ? p._ltx_original_prompt : undefined
    newParams.minimax_h3_reference_sequence = (p.minimax_h3_reference_sequence as boolean) ?? undefined
    newParams.minimax_h3_sequence_prompt_mode = isDirectorClip
      ? 'manual'
      : restoredH3SequencePromptMode
    newParams.minimax_h3_sequence_continuity = (p.minimax_h3_sequence_continuity as boolean) ?? undefined
    newParams.minimax_h3_sequence_clip_frames = (
      p.minimax_h3_sequence_clip_frames as number
    ) ?? undefined
    newParams.minimax_h3_sequence_memory_override = (
      p.minimax_h3_sequence_memory_override as boolean
    ) ?? undefined
    newParams.minimax_h3_camera_coverage = (
      p.minimax_h3_camera_coverage === 'continuous'
      || p.minimax_h3_camera_coverage === 'multi_shot'
    ) ? p.minimax_h3_camera_coverage : 'auto'
    newParams._h3_original_prompt = !isDirectorClip && (
      typeof p._h3_original_prompt === 'string'
      && p._h3_original_prompt.trim()
    ) ? p._h3_original_prompt : undefined
    // Restore (or explicitly clear) compiled H3 planning artifacts as one
    // unit. They are revalidated before submission, but stale prompts from
    // the previously selected gallery item must never hitchhike into a run.
    newParams.h3_window_prompts = !isDirectorClip && restoredH3WindowPrompts.length > 0
      ? restoredH3WindowPrompts
      : undefined
    newParams.h3_window_plan_signature = !isDirectorClip && typeof p.h3_window_plan_signature === 'string'
      ? p.h3_window_plan_signature
      : undefined
    newParams.h3_window_plan = restoredH3WindowPlan || undefined
    if (isDirectorClip) {
      // A restored clip is a reviewed historical prompt. Keep Studio's next
      // submission from applying a stale saved storyboard to that one-clip run.
      newParams.minimax_h3_window_storyboard = false
    }
    // Detect multi-clip output and reconstruct clips
    if (p.multi_prompts_gen_type === 3 && Array.isArray(p.image_start)) {
      // Director Mode joins per-clip prompts with `\n---CLIP_BOUNDARY---\n`
      // (see app/launch.py:7279). Studio Mode multi-shot joins with plain
      // `\n` (single-line prompts only). Split on the boundary token first
      // so Director prompts that contain their own newlines survive; fall
      // back to plain newline split for legacy Studio multi-clip sidecars
      // that don't carry the boundary marker.
      //
      // Before this fix: every internal `\n` in a Director clip prompt
      // became a clip break, doubling+ the clip count and leaving half of
      // them with the literal string `---CLIP_BOUNDARY---` as their prompt.
      // The visible symptom was "some prompts populate but others don't"
      // and start-image indices going to the wrong clips.
      const promptText = (p.prompt as string) || ''
      const CLIP_BOUNDARY = '\n---CLIP_BOUNDARY---\n'
      const promptLines = promptText.includes(CLIP_BOUNDARY)
        ? promptText.split(CLIP_BOUNDARY).map(s => s.trim()).filter(Boolean)
        : promptText.split('\n').map(s => s.trim()).filter(Boolean)
      const imagePaths = p.image_start as string[]
      // Per-clip durations (Director Mode populates this; Studio mode may not).
      // Saved by app/launch.py as part of raw_params before per-clip split;
      // survives onto the concat multiclip sidecar (see real sidecar example
      // in app/outputs/Testing04/...multiclip.meta.json line 13-26).
      const rawPerClipFrames = Array.isArray(p.per_clip_frames)
        ? (p.per_clip_frames as number[])
        : []
      const perClipFrames = restoredIsH3
        ? normalizeH3ClipFrameSchedule(
            rawPerClipFrames,
            restoredModelOptions?.frames_minimum ?? 124,
            restoredModelOptions?.frames_maximum ?? 345,
            restoredModelOptions?.frames_steps ?? 17,
          )
        : rawPerClipFrames
      if (perClipFrames.length > 0) {
        newParams.per_clip_frames = perClipFrames
        newParams.video_length = perClipFrames.reduce((total, value) => total + value, 0)
        newParams.sliding_window_size = Math.max(...perClipFrames)
      } else {
        newParams.per_clip_frames = undefined
      }
      // Per-clip keyframe images (Director Mode KFI feature). Array of arrays
      // — each inner array holds the keyframe paths for that clip. Studio
      // Mode multi-shot generations don't use this field today.
      const perClipKeyframes = Array.isArray(p.per_clip_keyframes) ? (p.per_clip_keyframes as string[][]) : []
      const clipCount = Math.max(promptLines.length, imagePaths.length, perClipFrames.length)
      const clips: MultiClip[] = []
      for (let i = 0; i < clipCount; i++) {
        clips.push({
          prompt: promptLines[i] || '',
          startImage: null,
          startImagePath: imagePaths[i] || null,
          endImage: null,
          endImagePath: null,
          durationFrames: perClipFrames[i] || undefined,
        })
      }
      set({ clips, singlePromptMode: false })
      newParams.image_mode = 2
      newParams.multi_prompts_gen_type = 3

      // Surface per-clip keyframes via image_refs + frames_positions so
      // ControlVideoSection's restore picks them up. NOTE: MultiClip's type
      // doesn't yet carry per-clip keyframes, so all clips' keyframes get
      // concatenated into a single image_refs array with "L" positions
      // (the same encoding launch.py uses at line 7353). Re-running the
      // generation will dispatch keyframes to clips by position order,
      // matching the original layout. Documented as a known limitation:
      // editing one clip's keyframes after restore affects the whole pool.
      if (perClipKeyframes.length > 0) {
        const flatRefs: string[] = []
        const flatPositions: string[] = []
        for (const clipKfs of perClipKeyframes) {
          if (Array.isArray(clipKfs)) {
            for (const kf of clipKfs) {
              if (kf) {
                flatRefs.push(kf)
                flatPositions.push('L')
              }
            }
          }
        }
        if (flatRefs.length > 0) {
          newParams.image_refs = flatRefs
          newParams.frames_positions = flatPositions.join(' ')
          // Ensure KFI is in video_prompt_type so ControlVideoSection
          // recognizes the inject-frame mode on restore.
          const vpt = newParams.video_prompt_type || ''
          if (!vpt.includes('KFI')) {
            newParams.video_prompt_type = vpt + 'KFI'
          }
        }
      }

      // Fetch clip images from upload URLs to show previews. Prefer
      // upload_filenames.image_start (already-extracted basenames) when
      // present; fall back to deriving basenames from params.image_start
      // paths so older sidecars without upload_filenames still restore.
      const uploadNames = Array.isArray(uploadFilenames?.image_start)
        ? uploadFilenames.image_start as string[]
        : imagePaths.map(p => (p || '').replace(/\\/g, '/').split('/').pop() || '')
      for (let i = 0; i < clipCount; i++) {
        const fname = uploadNames[i]
        if (fname) {
          const idx = i
          fetch(api.getFileUrl(fname))
            .then(r => r.ok ? r.blob() : null)
            .then(blob => {
              if (!blob) return
              const file = new File([blob], fname, { type: blob.type })
              get().setClipStartImage(idx, file)
            })
            .catch(() => {})
        }
      }
    } else {
      // Set or clear attachment paths from sidecar
      newParams.image_start = p.image_start ? (p.image_start as string) : ''
      set({ clips: [], singlePromptMode: false })
    }
    newParams.image_end = p.image_end ? (p.image_end as string) : ''

    let restoredPikaDuration = 0
    const restoredPikaRolling = restoredPikaFlex && !isPikaFlexSinglePass(restoredModelOptions)
      && (restoredModelOptions?.omni_reference
        ? newParams.minimax_h3_reference_sequence === true : newParams.minimax_h3_multi_window === true)
    if (restoredPikaFlex && !restoredPikaRolling) {
      const fps = restoredModelOptions?.fps ?? 24
      const minimumFrames = restoredModelOptions?.frames_minimum ?? 124
      const maximumFrames = h3MaximumFrames(restoredModelOptions, false)
        ?? restoredModelOptions?.frames_maximum ?? 362
      const frames = normalizeH3ClipFrames(
        Number(newParams.video_length) || minimumFrames,
        minimumFrames,
        maximumFrames,
        restoredModelOptions?.frames_steps ?? 17,
      )
      newParams.video_length = frames
      newParams.sliding_window_size = frames
      newParams.sliding_window_overlap = 0
      newParams.sliding_window_discard_last_frames = 0
      newParams.sliding_window_memory_override = false
      newParams.minimax_h3_extended_duration = false
      newParams.minimax_h3_multi_window = false
      newParams.minimax_h3_reference_sequence = false
      newParams.minimax_h3_sequence_clip_frames = undefined
      newParams.minimax_h3_sequence_memory_override = false
      newParams.minimax_h3_window_storyboard = false
      newParams.h3_window_prompts = undefined
      newParams.h3_window_plan_signature = undefined
      newParams.h3_window_plan = undefined
      newParams.multi_prompts_gen_type = 2
      newParams.per_clip_frames = undefined
      if (isPikaFlexSinglePass(restoredModelOptions)) {
        newParams._duration_planning_mode = 'duration'
      }
      restoredPikaDuration = frames / fps
    }

    // Rebuild lora weights from multipliers string
    const loraWeights: Record<string, number[]> = {}
    const loras = newParams.activated_loras || []
    const multParts = (newParams.loras_multipliers || '').split(' ').filter(Boolean)
    for (let i = 0; i < loras.length; i++) {
      const parts = (multParts[i] || '1.00').split(';').map(Number)
      loraWeights[loras[i]] = parts
    }

    // Restore duration from metadata
    const restoredDuration = restoredPikaFlex
      ? restoredPikaRolling
        ? Number(newParams.video_length) / (restoredModelOptions?.fps ?? 24)
        : restoredPikaDuration
      : Number(p.duration_seconds ?? p._duration_seconds ?? 0) || 0
    const restoredFishAutoDuration = restoredModelOptions?.speech_auto_duration === true && p.duration_seconds === 0
    // Restore post-processing settings from metadata
    const restoredSpatialUpsampling = (p.spatial_upsampling as string) || ''
    const restoredFilmGrainIntensity = (p.film_grain_intensity as number) || 0
    const restoredFilmGrainSaturation = (p.film_grain_saturation as number) || 0.5
    const restoredImageWorkflow: StudioImageWorkflow = _normalizeStudioImageWorkflow(
      p._studio_image_workflow,
    ) ?? (
      Number(p.image_mode || 0) === 2
        ? (String(p.video_guide_outpainting || '').replace(/^#/, '').trim()
            ? 'outpaint'
            : 'inpaint')
        : 'generate'
    )
    const restoredImageEdit = restoredImageWorkflow === 'image_edit'
      ? readStudioImageEditReceipt(p._studio_image_edit) : undefined
    if (restoredImageEdit) newParams.prompt = restoredImageEdit.instruction
    const restoredVideoWorkflow: StudioVideoWorkflow = _normalizeStudioVideoWorkflow(
      p._studio_video_workflow,
      model,
    ) ?? (p.video_source ? 'extend' : _isOmniVideoModel(model) ? 'references' : 'frames')
    if (model && getModelMode(modelType, model.family) === 'image') {
      newParams._studio_image_workflow = restoredImageWorkflow
    }
    if (model && getModelMode(modelType, model.family) === 'video') {
      newParams._studio_video_workflow = restoredVideoWorkflow
      const titleSettings = p._studio_title_settings
      newParams._studio_title_settings = restoredVideoWorkflow === 'titles'
        && titleSettings !== null
        && typeof titleSettings === 'object'
        && !Array.isArray(titleSettings)
        ? titleSettings as Record<string, unknown>
        : undefined
      // Specialized workflows normalize image_mode for the renderer before
      // the sidecar is written. Reconstruct the UI routing value from the
      // durable workflow marker so Extend/Blend do not reopen as Frames.
      if (restoredVideoWorkflow === 'extend') newParams.image_mode = 3
      else if (restoredVideoWorkflow === 'blend') newParams.image_mode = 4
      else if (newParams.image_mode !== 2) newParams.image_mode = 0
    }
    const restoreAudioTranscriptOptions = restoredModelMode === 'video'
      && ['frames', 'references'].includes(restoredVideoWorkflow)
      && Number(newParams.image_mode) === 0
    newParams.source_audio_transcript_in_prompt = restoreAudioTranscriptOptions
      && p.source_audio_transcript_in_prompt === true
    newParams.source_audio_transcript_for_enhancement = restoreAudioTranscriptOptions
      && p.source_audio_transcript_for_enhancement === true
    // Restore audio guide filename from upload_filenames. Fall back to
    // deriving basename from params.audio_guide for sidecars that pre-date
    // the upload_filenames extraction code.
    const _deriveBase = (val: unknown): string | null => {
      if (typeof val !== 'string' || !val) return null
      const bn = val.replace(/\\/g, '/').split('/').pop()
      return bn || null
    }
    const restoredImageGuide = _deriveBase(p.image_guide)
    const restoredImageMask = _deriveBase(p.image_mask)
    const restoredAudioGuideFilename = isDirectorClip
      ? _deriveBase(
          (typeof uploadFilenames?.audio_guide === 'string' ? uploadFilenames.audio_guide : null)
          || p.audio_guide,
        )
      : (typeof uploadFilenames?.audio_guide === 'string' ? uploadFilenames.audio_guide : null)
        || _deriveBase(p.audio_guide)
    const restoredAudioGuide2Filename =
      (typeof uploadFilenames?.audio_guide2 === 'string' ? uploadFilenames.audio_guide2 : null)
      || _deriveBase(p.audio_guide2)
    const restoredContinuePath = restoredVideoWorkflow === 'extend'
      ? String(p.video_source || '')
      : ''
    const restoredContinueName = (
      typeof uploadFilenames?.video_source === 'string'
        ? uploadFilenames.video_source
        : null
    ) || _deriveBase(restoredContinuePath)
    const restoredBlendAPath = restoredVideoWorkflow === 'blend'
      ? String(p._blend_clip_a || '')
      : ''
    const restoredBlendBPath = restoredVideoWorkflow === 'blend'
      ? String(p._blend_clip_b || '')
      : ''
    const restoredBlendAName = (
      typeof uploadFilenames?._blend_clip_a === 'string'
        ? uploadFilenames._blend_clip_a
        : null
    ) || _deriveBase(restoredBlendAPath)
    const restoredBlendBName = (
      typeof uploadFilenames?._blend_clip_b === 'string'
        ? uploadFilenames._blend_clip_b
        : null
    ) || _deriveBase(restoredBlendBPath)
    const restoredImageOutpaintPadding = (() => {
      const values = String(p.video_guide_outpainting || '')
        .replace(/^#/, '')
        .trim()
        .split(/\s+/)
        .map(Number)
      if (values.length !== 4 || values.some(value => !Number.isFinite(value))) {
        return null
      }
      return {
        top: values[0],
        bottom: values[1],
        left: values[2],
        right: values[3],
      }
    })()
    const _placeholderMediaFile = (name: string | null): File | null => {
      if (!name) return null
      const extension = name.split('.').pop()?.toLowerCase() || ''
      const type = ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'].includes(extension)
        ? `image/${extension === 'jpg' ? 'jpeg' : extension}`
        : extension === 'mov'
          ? 'video/quicktime'
          : 'video/mp4'
      // The backing server URL supplies the bytes. A zero-byte File retains
      // the original name/type for existing upload-card components without
      // downloading a multi-gigabyte source video into browser memory.
      return new File([], name, { type })
    }
    const restoredContinueFile = _placeholderMediaFile(restoredContinueName)
    const restoredBlendAFile = _placeholderMediaFile(restoredBlendAName)
    const restoredBlendBFile = _placeholderMediaFile(restoredBlendBName)
    const restoredVoiceReferencePath = String(p.voice_reference || '')
    const restoredVoiceReferenceName = (
      typeof uploadFilenames?.voice_reference === 'string'
        ? uploadFilenames.voice_reference
        : null
    ) || _deriveBase(restoredVoiceReferencePath)
    const restoredVoiceCloneRefs = (newParams.voice_clone_refs || []).map(
      (path, index) => ({
        path,
        filename: (
          Array.isArray(uploadFilenames?.voice_clone_refs)
            ? uploadFilenames.voice_clone_refs[index]
            : null
        ) || _deriveBase(path) || path,
      }),
    )
    // Restore TTS speaker names (1-6)
    const restoredSpeakerName1 = (p._tts_speaker_name1 as string) || ''
    const restoredSpeakerName2 = (p._tts_speaker_name2 as string) || ''
    const hasTtsRestoreState = (
      p._tts_voice_count !== undefined
      || typeof p._tts_original_prompt === 'string'
    )
    let inferredVoiceCount = 0
    if (hasTtsRestoreState) {
      for (let i = 1; i <= 6; i++) {
        const guideKey = i === 1 ? 'audio_guide' : `audio_guide${i}`
        if (String(p[`_tts_speaker_name${i}`] || '').trim() || String(p[guideKey] || '').trim()) {
          inferredVoiceCount = i
        }
      }
    }
    const restoredVoiceCount = hasTtsRestoreState
      ? Math.max(0, Math.min(6, p._tts_voice_count != null ? Number(p._tts_voice_count) || 0 : inferredVoiceCount))
      : 0
    const restoredVoices: TtsVoice[] = []
    for (let i = 0; i < restoredVoiceCount; i++) {
      const name = (p[`_tts_speaker_name${i + 1}`] as string) || ''
      const guideKey = i === 0 ? 'audio_guide' : `audio_guide${i + 1}`
      const path = typeof p[guideKey] === 'string' && p[guideKey]
        ? String(p[guideKey])
        : null
      const filename = String(p[`_tts_voice_filename${i + 1}`] || '') || (
        typeof uploadFilenames?.[guideKey] === 'string'
          ? uploadFilenames[guideKey] as string
          : null
      ) || _deriveBase(path)
      if (name || i < restoredVoiceCount) {
        restoredVoices.push({ name, filename, path,
          characterId: String(p[`_tts_character_id${i + 1}`] || '') || undefined,
          characterName: String(p[`_tts_character_name${i + 1}`] || '') || undefined,
        })
      }
    }

    const fps = restoredModelOptions?.fps ?? model?.fps ?? 16
    const restorePikaSingleWindow = restoredPikaFlex && !restoredPikaRolling && !isDirectorClip
    const restoredNativePassFrames = isDirectorClip
      ? newParams.sliding_window_size ?? newParams.video_length
      : restorePikaSingleWindow
        ? newParams.video_length
        : newParams.minimax_h3_sequence_clip_frames ?? newParams.sliding_window_size
    const restoreSavedWindowGeometry = (
      isDirectorClip || restoredPikaRolling || restorePikaSingleWindow
    )
      && restoredNativePassFrames != null
      && Number.isFinite(restoredNativePassFrames)
      && restoredNativePassFrames > 0
    if (restoreSavedWindowGeometry) {
      // A pencil load owns its exact native geometry. Hardware Auto remains
      // available when the user unlocks the window or chooses another setup.
      newParams.sliding_window_memory_override = true
      const needsSequence = Number(newParams.video_length) > restoredNativePassFrames
      if (restoredIsH3) {
        const omni = restoredModelOptions?.omni_reference === true
        newParams.minimax_h3_multi_window = !omni && needsSequence
        newParams.minimax_h3_reference_sequence = omni && needsSequence
        if (omni) {
          newParams.minimax_h3_sequence_clip_frames = restoredNativePassFrames
          newParams.minimax_h3_sequence_memory_override = true
        }
      }
    }

    set(s => ({
      sidebarMode: 'studio',
      restoredWindowSelectionKey: restoreSavedWindowGeometry
        ? h3WindowOverrideKey(modelType, String(newParams.resolution || ''))
        : null,
      ...(restoreSavedWindowGeometry ? {
        slidingWindowSeconds: restoredNativePassFrames / fps,
        slidingWindowLocked: true,
        ...(newParams.sliding_window_overlap != null
          ? { slidingWindowOverlap: newParams.sliding_window_overlap } : {}),
      } : {}),
      ...(isDirectorClip && s.enhanceOnGenerationRevision === restoreEnhancementRevision
        ? {
            // Keep a restored clip's reviewed prompt exact even when the
            // user's sticky default enables enhancement for new prompts.
            enhanceOnGeneration: false,
            enhanceOnGenerationRevision: s.enhanceOnGenerationRevision + 1,
          }
        : {}),
      ...(restoredModelMode ? { generationMode: restoredModelMode } : {}),
      ...(restoredModelMode ? {
        selectedModelPerMode: {
          ...s.selectedModelPerMode,
          [restoredModelMode]: modelType,
        },
      } : {}),
      params: { ...s.params, ...newParams },
      h3WindowPlan: restoredH3WindowPlan,
      loraWeights,
      startImage: null,
      endImage: null,
      imageRefs: [],  // Clear — will repopulate below if image_refs exist
      removeBackgroundRefs: Number(p.remove_background_images_ref || 0) > 0,
      ...(model && getModelMode(modelType, model.family) === 'image' ? {
        studioImageWorkflow: restoredImageWorkflow,
        imageWorkflowSourceFile: null,
        imageWorkflowSourcePath: String(p.image_guide || ''),
        imageWorkflowSourceUrl: restoredImageGuide
          ? api.getFileUrl(restoredImageGuide)
          : '',
        imageWorkflowMaskFile: null,
        imageWorkflowMaskPath: String(p.image_mask || ''),
        imageWorkflowMaskUrl: restoredImageMask
          ? api.getFileUrl(restoredImageMask)
          : '',
        ...(restoredImageOutpaintPadding
          ? { imageOutpaintPadding: restoredImageOutpaintPadding }
          : {}),
      } : {}),
      ...(model && getModelMode(modelType, model.family) === 'video' ? {
        studioVideoWorkflow: restoredVideoWorkflow,
      } : {}),
      // Clear source slots from the previously open workflow, then restore
      // the durable paths for Extend/Blend immediately. File blobs and media
      // dimensions are filled asynchronously below.
      continueVideo: restoredContinueFile,
      continueVideoPath: restoredContinuePath,
      continueVideoUrl: restoredContinueName
        ? api.getFileUrl(restoredContinueName)
        : '',
      continueVideoDuration: 0,
      blendClipA: restoredBlendAFile,
      blendClipAPath: restoredBlendAPath,
      blendClipAUrl: restoredBlendAName ? api.getFileUrl(restoredBlendAName) : '',
      blendClipADuration: 0,
      blendClipB: restoredBlendBFile,
      blendClipBPath: restoredBlendBPath,
      blendClipBUrl: restoredBlendBName ? api.getFileUrl(restoredBlendBName) : '',
      blendClipBDuration: 0,
      blendMode: p._blend_mode === 'insert' ? 'insert' : 'overlap',
      blendOverlapSec: Number(p._blend_overlap_sec ?? 3),
      blendTransitionSec: Number(p._blend_transition_sec ?? p._blend_overlap_sec ?? 5),
      blendMotionPrefixSec: Number(p._blend_motion_prefix_sec ?? 1),
      blendMotionSuffixSec: Number(p._blend_motion_suffix_sec ?? 1),
      blendAnchorStrength: Number(p._blend_anchor_strength ?? p.input_video_strength ?? 0.7),
      outputCount: newParams.repeat_generation || 1,
      ...(restoredDuration > 0 || restoredFishAutoDuration ? { durationSeconds: restoredDuration } : {}),
      spatialUpsampling: restoredSpatialUpsampling,
      filmGrainIntensity: restoredFilmGrainIntensity,
      filmGrainSaturation: restoredFilmGrainSaturation,
      audioGuideFilename: restoredAudioGuideFilename,
      audioGuide2Filename: restoredAudioGuide2Filename,
      directorVoiceRef: restoredVoiceReferenceName
        ? new File([], restoredVoiceReferenceName, { type: 'audio/wav' })
        : null,
      directorVoiceRefPath: restoredVoiceReferencePath || null,
      directorIdentityGuidanceScale: Number.isFinite(Number(p.identity_guidance_scale))
        ? Number(p.identity_guidance_scale)
        : 3,
      voiceCloneEnabled: newParams.voice_clone_enabled === true,
      voiceCloneMode: newParams.voice_clone_mode === 'two' ? 'two' : 'single',
      voiceCloneRefs: restoredVoiceCloneRefs,
      ...(restoredModelMode === 'audio' ? {
        selectedModelPerAudioSubMode: {
          ...s.selectedModelPerAudioSubMode,
          [(
            p._audio_sub_mode === 'music'
            || p._audio_sub_mode === 'sfx'
            || p._audio_sub_mode === 'speech'
              ? p._audio_sub_mode
              : isMusicModelType(modelType)
                ? 'music'
                : sfxModelTypes.has(modelType)
                  ? 'sfx'
                  : 'speech'
          )]: modelType,
        },
      } : {}),
      // TTS state
      ...(hasTtsRestoreState ? {
        ttsSpeakerName1: restoredSpeakerName1,
        ttsSpeakerName2: restoredSpeakerName2,
        ttsSpeakerNamesManual: true,
        ttsVoiceCount: restoredVoiceCount,
        ttsVoices: restoredVoices,
      } : {}),
    }))

    _rememberKreaIdentitySettings(get, set, modelType, newParams.custom_settings)

    if (restoredImageEdit) {
      const result = selectedOutputForRestore?.type === 'image' ? {
        id: selectedOutputForRestore.url,
        label: selectedOutputForRestore.name,
        url: selectedOutputForRestore.url,
      } : undefined
      useStudioImageEdit.getState().reopen(restoredImageEdit, result, false, false)
    }

    const _probeRestoredVideo = (
      file: File | null,
      path: string,
      url: string,
      apply: (file: File, path: string, url: string, duration: number) => void,
    ) => {
      if (!file || !path || !url || !file.type.startsWith('video/')) return
      const video = document.createElement('video')
      video.preload = 'metadata'
      video.muted = true
      video.onloadedmetadata = () => {
        apply(
          file,
          path,
          url,
          Number.isFinite(video.duration) ? video.duration : 0,
        )
        video.removeAttribute('src')
        video.load()
      }
      video.onerror = () => {
        video.removeAttribute('src')
        video.load()
      }
      video.src = url
    }
    _probeRestoredVideo(
      restoredContinueFile,
      restoredContinuePath,
      restoredContinueName ? api.getFileUrl(restoredContinueName) : '',
      get().setContinueVideo,
    )
    _probeRestoredVideo(
      restoredBlendAFile,
      restoredBlendAPath,
      restoredBlendAName ? api.getFileUrl(restoredBlendAName) : '',
      get().setBlendClipA,
    )
    _probeRestoredVideo(
      restoredBlendBFile,
      restoredBlendBPath,
      restoredBlendBName ? api.getFileUrl(restoredBlendBName) : '',
      get().setBlendClipB,
    )

    // Restore image refs as File objects (for image mode reference images)
    // Skip if this is a KFI (frames injection) output — those refs are handled by ControlVideoSection
    const imageRefPaths = newParams.image_refs || []
    const isKFI = (newParams.video_prompt_type || '').includes('KFI')
    if (imageRefPaths.length > 0 && !isKFI) {
      // Set the ref type from saved params
      const vpt = newParams.video_prompt_type || ''
      const refType = vpt.includes('K') && vpt.includes('I') ? 'KI' : vpt.includes('I') ? 'I' : 'KI'
      set({ imageRefType: refType })

      // Fetch all ref images in parallel, then set in original order
      const uploadedRefs = Array.isArray(uploadFilenames?.image_refs)
        ? uploadFilenames.image_refs
        : []
      const refPromises = imageRefPaths.map((refPath, index) => {
        const fname = _deriveBase(uploadedRefs[index] || refPath) || ''
        if (!fname) return Promise.resolve(null)
        // /file searches active/all workspaces and uploads, so both generated
        // references and newly uploaded images restore correctly.
        const url = isDirectorClip
          ? directorAssetUrl(refPath, uploadedRefs[index], 'image_refs', index)
          : api.getFileUrl(fname)
        if (!url) return Promise.resolve(null)
        return fetch(url)
          .then(r => r.ok ? r.blob() : null)
          .then(blob => blob ? new File([blob], fname, { type: blob.type || 'image/png' }) : null)
          .catch(() => null)
      })
      Promise.all(refPromises).then(files => {
        const ordered = files.filter((f): f is File => f !== null)
        set({ imageRefs: ordered })
      })
    }

    // Prefer the explicit requested duration. Audio models commonly keep a
    // placeholder video_length of 0/81, and edit/control-fps workflows write
    // the authoritative seconds separately. Only derive from frames for old
    // video sidecars that predate those fields.
    const frames = newParams.video_length || 81
    if (restoredDuration > 0 || restoredFishAutoDuration) {
      set({ durationSeconds: isDirectorClip || restoredPikaFlex
        ? restoredDuration : Math.round(restoredDuration * 10) / 10 })
    } else if (restoredModelMode === 'video' || restoredModelMode === 'avatar') {
      set({ durationSeconds: Math.round((frames / fps) * 10) / 10 })
    }
    if (restoredNativePassFrames && !isDirectorClip) {
      set({
        slidingWindowSeconds: restoredNativePassFrames / fps,
        slidingWindowLocked: newParams.minimax_h3_reference_sequence === true
          ? newParams.minimax_h3_sequence_memory_override === true
          : newParams.sliding_window_memory_override === true,
      })
    }
    if (newParams.sliding_window_overlap != null) {
      set({ slidingWindowOverlap: newParams.sliding_window_overlap })
    }

    // Derive resolution preset and aspect ratio
    const res = newParams.resolution || '1280x720'
    const resolutionSelection = findResolutionSelection(res, get().modelOptions)
    if (resolutionSelection) {
      set({
        resolutionPreset: resolutionSelection.preset,
        aspectRatio: resolutionSelection.ratio,
      })
    }

    // Restore start/end images as File objects. Director clip metadata can
    // carry workspace-relative asset paths, so retain those path segments in
    // the /file URL instead of reducing them to a basename.
    const startFile = (typeof uploadFilenames?.image_start === 'string'
      ? uploadFilenames.image_start
      : null) || _deriveBase(p.image_start)
    const endFile = (typeof uploadFilenames?.image_end === 'string'
      ? uploadFilenames.image_end
      : null) || _deriveBase(p.image_end)
    if (hadStartImage && startFile) {
      const startUrl = isDirectorClip
        ? directorAssetUrl(p.image_start, startFile, 'image_start')
        : api.getFileUrl(startFile)
      const startName = _deriveBase(
        directorAssetPath(p.image_start)
          || (typeof uploadFilenames?.image_start === 'string' ? uploadFilenames.image_start : '')
          || startFile,
      ) || startFile
      fetch(startUrl)
        .then(r => r.ok ? r.blob() : null)
        .then(blob => {
          if (!blob) return
          const file = new File([blob], startName, { type: blob.type })
          set({ startImage: file })
        })
        .catch(() => {})
    }
    if (hadEndImage && endFile) {
      const endUrl = isDirectorClip
        ? directorAssetUrl(p.image_end, endFile, 'image_end')
        : api.getFileUrl(endFile)
      const endName = _deriveBase(
        directorAssetPath(p.image_end)
          || (typeof uploadFilenames?.image_end === 'string' ? uploadFilenames.image_end : '')
          || endFile,
      ) || endFile
      fetch(endUrl)
        .then(r => r.ok ? r.blob() : null)
        .then(blob => {
          if (!blob) return
          const file = new File([blob], endName, { type: blob.type })
          set({ endImage: file })
        })
        .catch(() => {})
    }

    // ── Edit Mode restore ───────────────────────────────────────────────
    // If the sidecar carries edit_sub_mode, this output was made by the
    // Retake / Inpaint / Outpaint / Restyle / Edit Anything sub-modes.
    // Switch the sidebar into the matching mode and re-populate the
    // sub-mode-specific controls. The standard restore above already set
    // generationMode from the model family, so we override here when the
    // sidecar tag is authoritative.
    const editSubMode = (p.edit_sub_mode as string)
      || remakeEditSubMode(modelType) || ''
    const validEditSubModes = new Set([
      'retake', 'inpaint', 'restyle', 'outpaint', 'edit_anything', 'recast',
    ])
    if (validEditSubModes.has(editSubMode)) {
      const restoredEditWorkflow: StudioVideoWorkflow | null = editSubMode === 'edit_anything'
        ? 'prompt_edit'
        : editSubMode === 'restyle'
          ? 'repaint'
          : editSubMode === 'inpaint'
            ? null
            : editSubMode as StudioVideoWorkflow
      set(s => ({
        sidebarMode: 'studio',
        generationMode: 'avatar',
        ...(restoredEditWorkflow ? { studioVideoWorkflow: restoredEditWorkflow } : {}),
        editSubMode: editSubMode as 'retake' | 'inpaint' | 'restyle' | 'outpaint' | 'edit_anything' | 'recast',
        selectedModelPerMode: {
          ...s.selectedModelPerMode,
          avatar: modelType,
        },
      }))

      // Re-link the source video. The sidecar stores either edit_video_path
      // (preferred — set by the new endpoints) or falls back to retake_video.
      // We fetch the file by URL so the EditVideoUpload UI shows the same
      // clip the user originally edited.
      const editVideoPath = (
        (p.edit_video_path as string)
        || (p.retake_video as string)
        || (p.video_guide as string)
        || ''
      )
      if (editVideoPath) {
        const fname = (
          typeof uploadFilenames?.edit_video_path === 'string'
            ? uploadFilenames.edit_video_path
            : null
        ) || _deriveBase(editVideoPath) || ''
        const url = api.getFileUrl(fname)
        // A lightweight named File keeps every edit upload card populated;
        // the source bytes continue streaming from /file rather than being
        // duplicated into browser memory.
        if (fname) {
          const file = _placeholderMediaFile(fname)
          if (file) get().setEditVideo(file, editVideoPath, url, 0, '')
          const video = document.createElement('video')
          video.preload = 'metadata'
          video.src = url
          video.muted = true
          video.onloadedmetadata = () => {
            const duration = video.duration && isFinite(video.duration) ? video.duration : 0
            const resolution = `${video.videoWidth}x${video.videoHeight}`
            if (file) get().setEditVideo(file, editVideoPath, url, duration, resolution)
            video.removeAttribute('src')
            video.load()
          }
          video.onerror = () => {
            video.removeAttribute('src')
            video.load()
          }
          // If metadata never loads (file moved/deleted), still set the path
          // so the user can re-attach manually.
          set({ editVideoPath, editVideoUrl: url })
        }
      }

      // Trim range — applies to retake, inpaint, edit_anything, outpaint.
      const isViggleRemake = remakeEditSubMode(modelType) !== null
      const trimStart = (p.edit_start_time as number) ?? (p.outpaint_trim_start as number)
        ?? (isViggleRemake ? newParams.viggle_trim_start : undefined)
      const trimEnd = (p.edit_end_time as number) ?? (p.outpaint_trim_end as number)
        ?? (isViggleRemake ? newParams.viggle_trim_end : undefined)
      if (trimStart != null && trimStart >= 0) {
        set({ editStartTime: trimStart })
        if (editSubMode === 'outpaint') set({ outpaintTrimStart: trimStart })
      }
      if (trimEnd != null && trimEnd > 0) {
        set({ editEndTime: trimEnd })
        if (editSubMode === 'outpaint') set({ outpaintTrimEnd: trimEnd })
      }

      // Sub-mode-specific knobs
      if (editSubMode === 'retake' || editSubMode === 'inpaint' || editSubMode === 'edit_anything') {
        if (p.retake_strength != null) set({ editRetakeStrength: p.retake_strength as number })
        if (p.retake_engine) set({ editRetakeEngine: p.retake_engine as 'native' | 'legacy' })
        if (p.regenerate_audio != null) set({ editRegenerateAudio: !!p.regenerate_audio })
        const promptStrength = Number(p.edit_prompt_strength ?? p.guidance_scale)
        if (Number.isFinite(promptStrength)) set({ editPromptStrength: promptStrength })
      }
      if (editSubMode === 'inpaint') {
        if (p.edit_target) set({ editDetectedTarget: p.edit_target as string })
        if (p.edit_sam_target || p.edit_target) {
          set({ editSamTarget: String(p.edit_sam_target || p.edit_target) })
        }
        if (p.edit_invert_mask != null) set({ editInvertMask: !!p.edit_invert_mask })
        if (p.retake_masks_path) set({ editMasksPath: p.retake_masks_path as string })
      }
      if (editSubMode === 'edit_anything') {
        if (p.edit_anything_lora_strength != null) {
          set({ editAnythingLoraStrength: p.edit_anything_lora_strength as number })
        }
        set({
          editAnythingStartAnchor: typeof p.retake_user_start_anchor === 'string' && p.retake_user_start_anchor
            ? p.retake_user_start_anchor
            : null,
          editAnythingEndAnchor: typeof p.retake_user_end_anchor === 'string' && p.retake_user_end_anchor
            ? p.retake_user_end_anchor
            : null,
        })
      }
      if (editSubMode === 'restyle') {
        const savedRepaintMappings = Array.isArray(p.edit_repaint_region_mappings)
          ? p.edit_repaint_region_mappings
            .slice(0, 5)
            .map((raw, index): RepaintRegionMapping | null => {
              if (!raw || typeof raw !== 'object') return null
              const mapping = raw as Record<string, unknown>
              const source = String(mapping.source || '').trim()
              const target = String(mapping.target || '').trim()
              if (!source || !target) return null
              return {
                id: String(mapping.id || `repaint-${index + 1}`),
                source,
                target,
              }
            })
            .filter((mapping): mapping is RepaintRegionMapping => mapping !== null)
          : []
        const repaintFrame = String(p.edit_repaint_target_frame || p.image_start || '')
        const repaintFrameName = repaintFrame.replace(/\\/g, '/').split('/').pop() || ''
        set({
          editRepaintMappings: savedRepaintMappings,
          editRepaintResolutionProfile: p.edit_repaint_resolution_profile === '704p'
            ? '704p'
            : p.edit_repaint_resolution_profile === '512p'
              ? '512p'
              : '480p',
          editRepaintFrameFile: null,
          editRepaintFramePath: repaintFrame,
          editRepaintFrameUrl: repaintFrameName ? api.getFileUrl(repaintFrameName) : '',
        })
        if (repaintFrame && repaintFrameName) {
          const repaintUrl = api.getFileUrl(repaintFrameName)
          fetch(repaintUrl)
            .then(r => r.ok ? r.blob() : null)
            .then(blob => {
              if (!blob) return
              get().setEditRepaintFrame(
                new File([blob], repaintFrameName, { type: blob.type || 'image/png' }),
                repaintFrame,
                URL.createObjectURL(blob),
              )
            })
            .catch(() => {})
        }
      }
      if (editSubMode === 'recast') {
        const savedMappings = p.edit_recast_character_mappings
        if (Array.isArray(savedMappings)) {
          const restoredMappings = savedMappings
            .slice(0, 5)
            .map((raw, index): RecastCharacterMapping | null => {
              if (!raw || typeof raw !== 'object') return null
              const mapping = raw as Record<string, unknown>
              const refPath = String(mapping.ref_image_path || '')
              const target = String(mapping.target || '').trim()
              if (!refPath || !target) return null
              const refName = refPath.replace(/\\/g, '/').split('/').pop() || ''
              const additionalPaths = Array.isArray(mapping.additional_ref_image_paths)
                ? mapping.additional_ref_image_paths.map(path => String(path || '')).filter(Boolean)
                : []
              return {
                id: String(mapping.id || `recast-${index + 1}`),
                target,
                refFile: null,
                refPath,
                refUrl: api.getFileUrl(refName),
                additionalRefs: additionalPaths.map(path => {
                  const name = path.replace(/\\/g, '/').split('/').pop() || ''
                  return { file: null, path, url: api.getFileUrl(name) }
                }),
                referenceAlignedToSource: mapping.reference_aligned_to_source === true,
              }
            })
            .filter((mapping): mapping is RecastCharacterMapping => mapping !== null)
          if (restoredMappings.length > 0) {
            set({
              editRecastMappings: restoredMappings,
              editRecastTarget: restoredMappings[0].target,
              editRecastPersonCount: restoredMappings.length,
              editRecastRefFile: null,
              editRecastRefPath: restoredMappings[0].refPath,
              editRecastRefUrl: restoredMappings[0].refUrl,
              editRecastRefAligned: restoredMappings[0].referenceAlignedToSource,
            })
          }
        }
        if (!Array.isArray(savedMappings) || savedMappings.length === 0) {
          set(s => ({
            editRecastMappings: [{
              ...(s.editRecastMappings[0] || DEFAULT_RECAST_MAPPING),
              target: String(p.edit_recast_target || 'person'),
              referenceAlignedToSource: p.edit_recast_ref_aligned === true,
            }],
          }))
        }
        if (p.edit_recast_target) set({ editRecastTarget: p.edit_recast_target as string })
        if (p.edit_recast_person_count != null) {
          const count = Number(p.edit_recast_person_count)
          set({ editRecastPersonCount: Math.min(5, Math.max(1, Number.isFinite(count) ? Math.round(count) : 1)) })
        }
        set({
          editRecastIsolateReference: p.edit_recast_isolate_reference !== false,
          editRecastAutoFaceDetail: p.edit_recast_auto_face_detail !== false,
          editRecastEnhancePrompt: p.edit_recast_enhance_prompt === true,
          editRecastProtectBystanders: p.edit_recast_protect_bystanders === true,
          editRecastPreserveBystanders: p.edit_recast_preserve_bystanders !== undefined
            ? p.edit_recast_preserve_bystanders === true
            : p.edit_recast_preserve_scene_reference !== undefined
              ? p.edit_recast_preserve_scene_reference === true
              : true,
          editRecastUseRelighting: p.edit_recast_use_relighting === true,
          editRecastResolutionProfile: p.edit_recast_resolution_profile === '704p'
            ? '704p'
            : p.edit_recast_resolution_profile === '512p'
              ? '512p'
              : '480p',
        })
        const recastRef = (p.edit_recast_ref_path as string) || ''
        if (recastRef) {
          const refName = recastRef.replace(/\\/g, '/').split('/').pop() || ''
          // Recast references can be either uploads or Image-mode outputs.
          const refUrl = api.getFileUrl(refName)
          fetch(refUrl)
            .then(r => r.ok ? r.blob() : null)
            .then(blob => {
              if (!blob) return
              const file = new File([blob], refName, { type: blob.type || 'image/png' })
              get().setEditRecastRef(
                file,
                recastRef,
                URL.createObjectURL(file),
                p.edit_recast_ref_aligned === true,
              )
            })
            .catch(() => {})
        }
      }
      if (editSubMode === 'outpaint') {
        // Padding (pixels) — preserved as-is; the OutpaintCanvas reads
        // outpaintAspect + outpaintVideoBox to compose, but we also mirror
        // the pixel pads to outpaintPadding so legacy code paths line up.
        const padTop = (p.outpaint_pad_top as number) ?? 0
        const padBottom = (p.outpaint_pad_bottom as number) ?? 0
        const padLeft = (p.outpaint_pad_left as number) ?? 0
        const padRight = (p.outpaint_pad_right as number) ?? 0
        set({ outpaintPadding: { top: padTop, bottom: padBottom, left: padLeft, right: padRight } })

        const canvasW = Number(p._outpaint_canvas_w ?? p.outpaint_canvas_w) || 0
        const canvasH = Number(p._outpaint_canvas_h ?? p.outpaint_canvas_h) || 0
        const savedAspect = String(p.outpaint_aspect || '') as OutpaintAspect
        const validSavedAspect = (
          savedAspect === 'source'
          || _OUTPAINT_ASPECT_RATIOS.some(([aspect]) => aspect === savedAspect)
        )
        let restoredAspect: OutpaintAspect | null = validSavedAspect ? savedAspect : null
        if (!restoredAspect) {
          let aspectW = canvasW
          let aspectH = canvasH
          if (aspectW <= 0 || aspectH <= 0) {
            const resolutionMatch = /^(\d+)x(\d+)$/i.exec(String(p.resolution || '').trim())
            if (resolutionMatch) {
              aspectW = Number(resolutionMatch[1])
              aspectH = Number(resolutionMatch[2])
            }
          }
          restoredAspect = _inferOutpaintAspect(aspectW, aspectH)
        }
        if (restoredAspect) set({ outpaintAspect: restoredAspect })
        if (p.outpaint_resolution_preset) {
          set({ outpaintResolutionPreset: p.outpaint_resolution_preset as 'auto' | '480p' | '540p' | '720p' | '1080p' })
        }
        if (p.outpaint_source_preservation != null) {
          set({ outpaintSourcePreservation: p.outpaint_source_preservation as number })
        }
        if (p.outpaint_lora_strength_ui != null) {
          set({ outpaintLoraStrength: p.outpaint_lora_strength_ui as number })
        }
        if (p.outpaint_mask_preserving != null) {
          set({ outpaintMaskPreserving: !!p.outpaint_mask_preserving })
        }
        const savedOutpaintWindow = Number(
          p.edit_outpaint_sliding_window_size ?? p.sliding_window_size,
        )
        if (Number.isFinite(savedOutpaintWindow) && savedOutpaintWindow > 0) {
          set({ outpaintWindowSize: Math.round(savedOutpaintWindow) })
        }
        const savedOutpaintOverlap = Number(p.sliding_window_overlap)
        if (Number.isFinite(savedOutpaintOverlap) && savedOutpaintOverlap >= 0) {
          set({ outpaintWindowOverlap: Math.round(savedOutpaintOverlap) })
        }

        // Recompute the canvas-relative video box from saved pad pixels +
        // saved canvas dimensions, so the OutpaintCanvas reproduces the
        // exact composition. Falls back to centered-fit if anything is
        // missing.
        if (canvasW > 0 && canvasH > 0) {
          const savedX = Number(p._outpaint_overlay_x ?? p.outpaint_overlay_x ?? padLeft)
          const savedY = Number(p._outpaint_overlay_y ?? p.outpaint_overlay_y ?? padTop)
          const srcW = Number(p._outpaint_overlay_w ?? p.outpaint_overlay_w)
            || (canvasW - padLeft - padRight)
          const srcH = Number(p._outpaint_overlay_h ?? p.outpaint_overlay_h)
            || (canvasH - padTop - padBottom)
          if (srcW > 0 && srcH > 0) {
            set({
              outpaintVideoBox: {
                x: savedX / canvasW,
                y: savedY / canvasH,
                w: srcW / canvasW,
                h: srcH / canvasH,
              },
            })
          }
        }

        // Audio/sync toggles
        if (p._outpaint_preserve_audio != null || p.outpaint_preserve_source_audio != null) {
          set({
            outpaintPreserveSourceAudio: !!(
              p._outpaint_preserve_audio ?? p.outpaint_preserve_source_audio
            ),
          })
        }
        if (p._outpaint_lock_source_pixels != null || p.outpaint_lock_source_pixels != null) {
          set({
            outpaintLockSourcePixels: !!(
              p._outpaint_lock_source_pixels ?? p.outpaint_lock_source_pixels
            ),
          })
        }
        if (p._outpaint_trim_smear != null || p.outpaint_trim_smear != null) {
          set({
            outpaintTrimSmear: !!(
              p._outpaint_trim_smear ?? p.outpaint_trim_smear
            ),
          })
        }
      }
    }
  },

  rerollGeneration: async () => {
    // Await the (now async, self-healing) settings load before generating, so a
    // slow on-demand metadata fetch can't let the reroll fire with stale params.
    await get().loadSettingsFromOutput()
    // Small delay to let state settle, then generate
    setTimeout(() => get().startGeneration(), 100)
  },

  rejoinClipGroup: async (groupId, workspace) => {
    try {
      const result = await api.rejoinClips(groupId, undefined, workspace)
      await get().loadOutputs()
      const newIdx = get().outputs.findIndex(o => o.name === result.filename && (!workspace || o.workspace === workspace))
      if (newIdx >= 0) get().setSelectedOutput(newIdx)
    } catch (e) {
      console.error('Failed to rejoin clips:', e)
    }
  },

  deleteSelectedOutput: async (target) => {
    const outputs = get().filteredOutputs()
    const idx = get().selectedOutput
    const output = target || outputs[idx]
    if (!output) return { ok: false, error: 'No media is selected.' }

    try {
      await api.deleteOutput(output.name, output.workspace)
      const outputIndex = outputs.findIndex(o => outputIdentity(o) === outputIdentity(output))
      get().removeOutputFromGallery(output, outputIndex >= 0 ? outputIndex : idx)
      if (output.director_group) await get().refreshOutputs()
      return { ok: true }
    } catch (e) {
      console.error('Failed to delete output:', e)
      return { ok: false, error: e instanceof Error ? e.message : String(e) }
    }
  },

  // ── Director Pipeline (server-side) ──────────────────────────────
  startDirectorPipeline: async (mode = 'now') => {
    const state = get()
    if (mode === 'queue') {
      set({ directorQueueLoading: true, directorError: null })
    } else {
      set({ directorLoading: true, directorError: null })
    }
    const { directorPlannedClips, directorSceneDescription,
            directorAudioPath, directorAnalysis, directorReferenceImagePath,
            directorAutoMode, directorSeamless, directorShotImageGuidance,
            directorResolution, directorAspectRatio,
            directorVideoMaxShotFramesByModel, directorH3TurboModeByModel,
            directorH3ExperimentalLorasByModel,
            directorH3TurboPresetByModel, directorH3SolModeByModel, directorH3SlaModeByModel,
            directorH3VedaModeByModel,
            directorH3FirstBlockCacheByModel,
            directorH3FirstBlockCacheMultiplierByModel,
            directorH3FirstBlockCacheWarmupByModel,
            selectedModelPerMode, savedParamsPerMode, savedLoraPerMode,
            directorSpeakerMappings, directorImageSpatialUpsampling,
            directorImageFilmGrainIntensity, directorImageFilmGrainSaturation,
            directorVideoSpatialUpsampling, directorVideoFilmGrainIntensity,
            directorVideoFilmGrainSaturation, directorVideoSelfRefiner,
            shortFilmPath, shortFilmCharacters, shortFilmTargetDuration,
            shortFilmNarrative } = state

    const selectedImageModel = selectedModelPerMode.image || 'flux2_klein_9b'
    const selectedVideoModel = selectedModelPerMode.video || DEFAULT_DIRECTOR_VIDEO_MODEL
    const selectedVideoDefinition = state.models.find(
      model => model.model_type === selectedVideoModel,
    )
    const usesH3OmniReferences = (
      selectedVideoModel.toLowerCase().startsWith('minimax_h3_ref2va')
      ||
      selectedVideoDefinition?.director?.video_strategy === 'omni_reference'
    )
    const directorH3References = usesH3OmniReferences
      ? state.directorH3References.map(reference => ({ ...reference }))
      : []
    const exactDriveReferences = directorH3References.filter(
      reference => (reference.type === 'audio' && (reference.audio_intent || 'voice') === 'drive')
        || (reference.type === 'video' && _videoAudioRole(reference) === 'drive'),
    )
    if (exactDriveReferences.length > 1) {
      set({
        directorLoading: false,
        directorQueueLoading: false,
        directorError: 'H3 Omni accepts one Music / performance timeline. Change additional audio references to Voice or Style.',
      })
      return
    }
    const exactDriveReference = exactDriveReferences[0]
    const exactDriveDuration = Number(exactDriveReference?.type === 'video'
      ? exactDriveReference.audio_duration_seconds
      : exactDriveReference?.duration_seconds)
    const analyzedDuration = Number(directorAnalysis?.duration)
    if (
      exactDriveReference
      && shortFilmPath !== 'story'
      && Number.isFinite(exactDriveDuration) && exactDriveDuration > 0
      && Number.isFinite(analyzedDuration) && analyzedDuration > 0
      && Math.abs(exactDriveDuration - analyzedDuration) > 0.75
    ) {
      set({
        directorLoading: false,
        directorQueueLoading: false,
        directorError: `The H3 Omni performance timeline is ${exactDriveDuration.toFixed(1)}s, but Director planned this project for ${analyzedDuration.toFixed(1)}s. Use the same track as Director’s main audio, or re-analyze that track first.`,
      })
      return
    }
    const effectiveDirectorAudioPath = exactDriveReference?.type === 'video'
      ? exactDriveReference.audio_path || directorAudioPath
      : exactDriveReference?.path || directorAudioPath

    // Director model choices are independent from whichever Studio model was
    // edited most recently. Hydrate each selected model's own tuned defaults,
    // then reuse saved Studio overrides only when they explicitly belong to
    // that same model. This prevents a distilled model's settings from
    // leaking into a full model (or vice versa) after a Director-only switch.
    const [imageModelDefaults, videoModelDefaults, fetchedImageOptions, fetchedVideoOptions] = await Promise.all([
      api.fetchDefaults(selectedImageModel).catch(() => ({})),
      api.fetchDefaults(selectedVideoModel).catch(() => ({})),
      api.fetchModelOptions(selectedImageModel).catch(() => null),
      api.fetchModelOptions(selectedVideoModel).catch(() => null),
    ])
    const cachedVideoOptions = state.modelOptions?.model_type === selectedVideoModel
      ? state.modelOptions
      : null
    const directorVideoOptions = fetchedVideoOptions || cachedVideoOptions
    const directorFixedMediaStrength = directorModelUsesFixedMediaStrength(
      selectedVideoModel,
      directorVideoOptions?.architecture
        || state.models.find(model => model.model_type === selectedVideoModel)?.architecture,
    )
    const directorImageOptions = fetchedImageOptions
    const directorImageResolution = resolveResolution(
      directorImageOptions,
      directorResolution,
      directorAspectRatio,
    )
    const directorVideoResolution = resolveResolution(
      directorVideoOptions,
      directorResolution,
      directorAspectRatio,
    )
    const fps = directorVideoOptions?.fps ?? 16
    const savedImageParams = savedParamsPerMode.image || {}
    const savedVideoParams = savedParamsPerMode.video || {}
    const matchingImageParams = savedImageParams.model_type === selectedImageModel
      ? savedImageParams
      : {}
    const matchingVideoParams = savedVideoParams.model_type === selectedVideoModel
      ? savedVideoParams
      : {}
    const rawDefaultVideoSteps = (
      directorVideoOptions?.default_num_inference_steps
      ?? (videoModelDefaults as Record<string, unknown>).num_inference_steps
      ?? 8
    )
    const parsedDefaultVideoSteps = Number(rawDefaultVideoSteps)
    const defaultVideoSteps = Number.isFinite(parsedDefaultVideoSteps) && parsedDefaultVideoSteps > 0
      ? Math.max(1, Math.min(50, Math.round(parsedDefaultVideoSteps)))
      : 8
    const configuredVideoSteps = state.directorVideoInferenceStepsByModel[selectedVideoModel]
    // A model may publish a fixed distilled recipe. In that case the model
    // default wins even if an older adjustable build left an override behind.
    let directorVideoSteps = directorVideoOptions?.lock_inference_steps
      ? defaultVideoSteps
      : (configuredVideoSteps ?? defaultVideoSteps)
    const directorTurboOption = directorVideoOptions?.minimax_h3_turbo
    const directorTurboPresets = directorTurboOption?.presets?.length
      ? directorTurboOption.presets
      : directorTurboOption
        ? [{
            id: directorTurboOption.preset_id,
            label: directorTurboOption.version_label,
            status: 'validated',
            filename: directorTurboOption.filename,
            steps: directorTurboOption.steps,
            weight: directorTurboOption.weight,
            weight_min: 0.5,
            weight_max: 1.0,
            description: directorTurboOption.guide,
            revision: '',
          }]
        : []
    const directorTurboPreset = (
      directorTurboPresets.find(
        preset => preset.id === directorH3TurboPresetByModel[selectedVideoModel],
      )
      || directorTurboPresets.find(
        preset => preset.id === directorTurboOption?.preset_id,
      )
      || directorTurboPresets[0]
    )
    const savedDirectorVideoLoras = savedLoraPerMode.video
    const directorTurboDefault = directorH3TurboModeByModel[selectedVideoModel] == null
      && directorTurboOption?.default_enabled === true
    const directorTurboEnabled = Boolean(
      directorTurboOption && directorTurboPreset
      && (directorTurboDefault || (
        directorH3TurboModeByModel[selectedVideoModel] === true
        && savedDirectorVideoLoras?.activated_loras?.includes(directorTurboPreset.filename)
      ))
    )
    if (directorTurboEnabled) directorVideoSteps = directorTurboPreset!.steps
    const directorVedaEnabled = directorH3VedaEnabled(
      directorVideoOptions, selectedVideoModel, directorH3VedaModeByModel,
    )
    const directorSolEnabled = Boolean(
      directorVideoOptions?.sol_attention
      && directorVideoOptions.sol_attention_status?.supported
      && directorH3SolModeByModel[selectedVideoModel] === true
      && !directorVedaEnabled
    )
    const directorSlaEnabled = !directorVedaEnabled && directorH3SlaEnabled(
      directorVideoOptions, selectedVideoModel, directorH3SlaModeByModel, directorH3SolModeByModel,
    )
    const directorFirstBlockCacheEnabled = Boolean(
      directorVideoOptions?.first_block_cache
      && directorH3FirstBlockCacheByModel[selectedVideoModel] === true
    )
    const cacheChoices = directorVideoOptions?.skip_steps_multiplier_choices || []
    const requestedCacheMultiplier = (
      directorH3FirstBlockCacheMultiplierByModel[selectedVideoModel]
      ?? directorVideoOptions?.default_skip_steps_multiplier
      ?? 0.08
    )
    const directorCacheMultiplier = cacheChoices.length
      ? cacheChoices.reduce((closest, choice) => (
          Math.abs(choice[1] - requestedCacheMultiplier)
            < Math.abs(closest - requestedCacheMultiplier)
            ? choice[1]
            : closest
        ), cacheChoices[0][1])
      : requestedCacheMultiplier
    const directorCacheWarmup = Math.max(0, Math.min(75, Math.round((
      directorH3FirstBlockCacheWarmupByModel[selectedVideoModel]
      ?? directorVideoOptions?.default_skip_steps_start_step_perc
      ?? 25
    ) / 5) * 5))
    const directorMaxShotFrames = directorVideoMaxShotFramesByModel[selectedVideoModel]

    // Upload all reference images (main + character + location) if not already uploaded
    let refImagePath = directorReferenceImagePath
    if (!refImagePath && state.directorReferenceImage) {
      try {
        const uploaded = await api.uploadImage(state.directorReferenceImage)
        refImagePath = uploaded.path
        set({ directorReferenceImagePath: refImagePath })
      } catch (e) {
        console.error('Failed to upload reference image for pipeline:', e)
      }
    }
    // Upload character refs that haven't been uploaded yet
    const charPaths = [...state.directorCharacterRefPaths]
    for (let i = charPaths.length; i < state.directorCharacterRefs.length; i++) {
      try {
        const uploaded = await api.uploadImage(state.directorCharacterRefs[i])
        charPaths.push(uploaded.path)
      } catch { /* skip failed uploads */ }
    }
    if (charPaths.length > state.directorCharacterRefPaths.length) {
      set({ directorCharacterRefPaths: charPaths })
    }
    // Upload location refs that haven't been uploaded yet
    const locPaths = [...state.directorLocationRefPaths]
    for (let i = locPaths.length; i < state.directorLocationRefs.length; i++) {
      try {
        const uploaded = await api.uploadImage(state.directorLocationRefs[i])
        locPaths.push(uploaded.path)
      } catch { /* skip failed uploads */ }
    }
    if (locPaths.length > state.directorLocationRefPaths.length) {
      set({ directorLocationRefPaths: locPaths })
    }
    const supportsVoiceReference = (
      selectedVideoDefinition?.director?.supports_voice_reference === true
    )
    const voiceReferenceMode = (
      selectedVideoDefinition?.director?.voice_reference_mode ?? 'none'
    )

    // Voice Reference is an LTX-2 ID-LoRA or a native H3 Omni audio
    // reference. Keep the local selection across model switches, but only
    // upload and submit it when the selected Director model can consume it.
    let voiceRefPath = state.directorVoiceRefPath
    if (supportsVoiceReference && !voiceRefPath && state.directorVoiceRef) {
      try {
        const uploaded = await api.uploadAudio(state.directorVoiceRef)
        voiceRefPath = uploaded.path
        set({ directorVoiceRefPath: voiceRefPath })
      } catch { /* skip */ }
    }

    // A reviewed project is a frozen edit decision, not a request to ask the
    // LLM to invent a new plan. Upload any user-edited scene images and pass
    // the exact prompts/timeline to the new immutable revision.
    let preparedClipImagePaths: string[] | undefined
    if (state.directorClipPlans.length > 0) {
      const paths: string[] = []
      for (let index = 0; index < state.directorClipPlans.length; index++) {
        const image = state.directorClipImages.find(item => item.clipIndex === index)
        if (!image) {
          paths.length = 0
          break
        }
        if (image.file && image.file.size > 0) {
          try {
            const uploaded = await api.uploadImage(image.file)
            paths.push(uploaded.path)
          } catch {
            paths.length = 0
            break
          }
        } else if (image.filename) {
          paths.push(image.filename)
        } else {
          paths.length = 0
          break
        }
      }
      if (paths.length === state.directorClipPlans.length) {
        preparedClipImagePaths = paths
      }
    }

    // Determine pipeline type
    let pipelineType = 'music_video'
    if (shortFilmPath === 'story') pipelineType = 'short_film_story'
    else if (shortFilmPath === 'audio') pipelineType = 'short_film_audio'

    const pipelineParams: Record<string, unknown> = {
      pipeline_type: pipelineType,
      use_lyrics_context: pipelineType === 'music_video' && state.directorUseLyricsContext,
      ...(pipelineType === 'music_video' && !state.directorSeamless
        ? {director_music_clip_seconds: state.directorMusicClipSeconds} : {}),
      // Held work and reviewed revisions cannot pause for browser review.
      auto_mode: mode === 'queue' || state.directorClipPlans.length > 0
        ? true : directorAutoMode,
      workspace: get().activeWorkspace,
      _director_project_id: state.directorProjectId || undefined,
      _director_parent_pipeline_id: state.directorSourcePipelineId || undefined,
      scene_description: directorSceneDescription,
      audio_path: effectiveDirectorAudioPath,
      // Audio analysis already produced this reusable stem for transcription.
      // LTX-2.5 can condition mouth motion on it while Director keeps the
      // untouched song as the final joined soundtrack.
      audio_vocals_path: effectiveDirectorAudioPath === directorAudioPath
        ? (directorAnalysis?.vocals_path || undefined)
        : undefined,
      reference_image_path: refImagePath,
      ...(usesH3OmniReferences ? {
        minimax_h3_references: directorH3References,
        minimax_h3_reference_detail: state.directorH3ReferenceDetail,
      } : {}),
      character_ref_paths: charPaths.length > 0 ? charPaths : undefined,
      character_ref_labels: state.directorCharacterRefLabels.length > 0 ? state.directorCharacterRefLabels : undefined,
      location_ref_paths: locPaths.length > 0 ? locPaths : undefined,
      location_ref_labels: state.directorLocationRefLabels.length > 0 ? state.directorLocationRefLabels : undefined,
      planned_clips: directorPlannedClips,
      prepared_clip_plans: state.directorClipPlans.length > 0
        ? state.directorClipPlans : undefined,
      prepared_planned_clips: state.directorClipPlans.length > 0
        ? directorPlannedClips : undefined,
      prepared_clip_image_paths: preparedClipImagePaths,
      seamless: directorSeamless,
      shot_image_guidance: directorShotImageGuidance,
      director_resolution_preset: directorResolution,
      director_aspect_ratio: directorAspectRatio,
      director_max_shot_frames: directorMaxShotFrames,
      fps,
      frames_steps: directorVideoOptions?.frames_steps ?? 4,
      frames_minimum: directorVideoOptions?.frames_minimum ?? 5,

      // Director v2 flag — see prior callsites: ?? not || so explicit
      // user toggle-off is respected (legacy v1), only fall back to
      // true when the field is undefined.
      use_director_v2: state.servicesConfig?.use_director_v2 ?? true,

      // LLM
      llm_model_id: state.servicesConfig?.llm_model_id || state.llmStatus?.model_id,
      llm_device: state.servicesConfig?.llm_device || state.llmStatus?.device,
      llm_provider: state.servicesConfig?.llm_provider || 'local',
      lyrics: directorAnalysis?.lyrics || '',
      bpm: directorAnalysis?.bpm,
      speaker_mappings: directorSpeakerMappings,
      characters: shortFilmCharacters,
      target_duration: shortFilmTargetDuration,
      narrative_mode: shortFilmNarrative,

      // Image gen settings
      image_model: selectedImageModel,
      image_params: {
        ...imageModelDefaults,
        ...matchingImageParams,
        resolution: directorImageResolution,
      },
      image_loras: savedLoraPerMode.image || {},
      image_spatial_upsampling: directorImageSpatialUpsampling,
      image_film_grain_intensity: directorImageFilmGrainIntensity,
      image_film_grain_saturation: directorImageFilmGrainSaturation,

      // Video gen settings
      video_model: selectedVideoModel,
      video_params: {
        ...videoModelDefaults,
        ...matchingVideoParams,
        // Director owns this value. Studio's Advanced step count is separate
        // state and must not leak into a new Director project.
        num_inference_steps: directorVideoSteps,
        resolution: directorVideoResolution,
        minimax_h3_turbo_mode: directorTurboEnabled,
        minimax_h3_experimental_loras: directorVideoOptions?.experimental_loras_available === true
          && directorH3ExperimentalLorasByModel[selectedVideoModel] === true,
        minimax_h3_turbo_preset: directorTurboPreset?.id,
        override_attention: directorVedaEnabled
          ? 'veda'
          : directorSlaEnabled
          ? 'sla'
          : directorSolEnabled
            ? 'sol'
            : directorVideoOptions?.sla_attention_default
              ? 'sdpa'
              : '',
        skip_steps_cache_type: directorFirstBlockCacheEnabled ? 'first_block' : '',
        skip_steps_multiplier: directorCacheMultiplier,
        skip_steps_start_step_perc: directorCacheWarmup,
        ...(directorFixedMediaStrength ? { input_video_strength: 1.0 } : {}),
      },
      video_loras: (directorVideoOptions?.loras_disabled
        || (directorVideoOptions?.experimental_loras_available === true
          && directorH3ExperimentalLorasByModel[selectedVideoModel] !== true))
        ? {
            activated_loras: [],
            loras_multipliers: '',
            loraWeights: {},
            availableLoras: [],
          }
        : savedLoraPerMode.video || {},
      video_spatial_upsampling: sanitizeH3VaeUpsampling(
        directorVideoSpatialUpsampling,
        directorVideoOptions,
        0,
      ),
      video_film_grain_intensity: directorVideoFilmGrainIntensity,
      video_film_grain_saturation: directorVideoFilmGrainSaturation,
      video_self_refiner: directorVideoSelfRefiner,
      audio_scale: directorFixedMediaStrength ? 1.0 : get().directorAudioScale,

      // Voice identity: LTX uses the CelebVHQ ID-LoRA; H3 Omni maps the
      // same upload into each shot's native Ref2VA manifest.
      ...(supportsVoiceReference && voiceRefPath ? {
        voice_reference: voiceRefPath,
        ...(voiceReferenceMode === 'id_lora' ? {
          identity_guidance_scale: state.directorIdentityGuidanceScale,
        } : {}),
      } : {}),

      // Presentation/editor state is saved beside the immutable renderer
      // request so Open & Edit can restore everything the user sees without
      // rerunning analysis or planning.
      director_ui_snapshot: {
        snapshot_version: 1,
        directorSkill: state.directorSkill,
        directorUseLyricsContext: pipelineType === 'music_video'
          && state.directorUseLyricsContext,
        directorExpectedSingerCount: pipelineType === 'music_video'
          ? state.directorExpectedSingerCount : null,
        directorStep: state.directorStep,
        directorSceneDescription: state.directorSceneDescription,
        directorAudioName: exactDriveReference?.filename
          || state.directorAudioFile?.name || null,
        directorAnalysis: state.directorAnalysis,
        directorPlannedClips: state.directorPlannedClips,
        directorEnergyBias: state.directorEnergyBias,
        directorClipPlans: state.directorClipPlans,
        directorSpeakers: state.directorSpeakers,
        directorSpeakerMappings: state.directorSpeakerMappings,
        directorAutoMode: state.directorAutoMode,
        directorSeamless: state.directorSeamless,
        directorShotImageGuidance: state.directorShotImageGuidance,
        directorLlmLog: state.directorLlmLog,
        directorResolution: state.directorResolution,
        directorAspectRatio: state.directorAspectRatio,
        directorCharacterRefLabels: state.directorCharacterRefLabels,
        directorLocationRefLabels: state.directorLocationRefLabels,
        directorH3ReferenceDetail: state.directorH3ReferenceDetail,
        directorVoiceRefName: state.directorVoiceRef?.name || null,
        directorIdentityGuidanceScale: state.directorIdentityGuidanceScale,
        directorMusicSource: state.directorMusicSource,
        directorMusicModel: state.directorMusicModel,
        directorSongDescription: state.directorSongDescription,
        directorSongInstrumental: state.directorSongInstrumental,
        directorSongStyle: state.directorSongStyle,
        directorSongLyrics: state.directorSongLyrics,
        directorSongDuration: state.directorSongDuration,
        directorMusicClipSeconds: state.directorMusicClipSeconds,
        directorVideoInferenceStepsByModel: state.directorVideoInferenceStepsByModel,
        directorVideoMaxShotFramesByModel: state.directorVideoMaxShotFramesByModel,
        directorH3TurboModeByModel: state.directorH3TurboModeByModel,
        directorH3ExperimentalLorasByModel: state.directorH3ExperimentalLorasByModel,
        directorH3TurboPresetByModel: state.directorH3TurboPresetByModel,
        directorH3SolModeByModel: state.directorH3SolModeByModel,
        directorH3SlaModeByModel: state.directorH3SlaModeByModel,
        directorH3VedaModeByModel: state.directorH3VedaModeByModel,
        directorH3FirstBlockCacheByModel: state.directorH3FirstBlockCacheByModel,
        directorH3FirstBlockCacheMultiplierByModel: state.directorH3FirstBlockCacheMultiplierByModel,
        directorH3FirstBlockCacheWarmupByModel: state.directorH3FirstBlockCacheWarmupByModel,
        directorImageSpatialUpsampling: state.directorImageSpatialUpsampling,
        directorImageFilmGrainIntensity: state.directorImageFilmGrainIntensity,
        directorImageFilmGrainSaturation: state.directorImageFilmGrainSaturation,
        directorVideoSpatialUpsampling: state.directorVideoSpatialUpsampling,
        directorVideoFilmGrainIntensity: state.directorVideoFilmGrainIntensity,
        directorVideoFilmGrainSaturation: state.directorVideoFilmGrainSaturation,
        directorVideoSelfRefiner: state.directorVideoSelfRefiner,
        directorAudioScale: state.directorAudioScale,
        shortFilmCharacters: state.shortFilmCharacters,
        shortFilmTargetDuration: state.shortFilmTargetDuration,
        shortFilmNarrative: state.shortFilmNarrative,
      },
    }

    try {
      if (mode === 'queue') {
        const queue = state.directorQueueEditingEntryId
          ? await api.updateDirectorQueueEntry(
              state.directorQueueEditingEntryId,
              pipelineParams,
            )
          : await api.enqueueDirectorPipeline(pipelineParams)
        set({
          directorQueue: queue,
          directorQueueLoading: false,
          directorQueueEditingEntryId: null,
          directorError: null,
        })
        return
      }
      const { pipeline_id } = await api.startPipeline(pipelineParams)
      _directorPipelineAttachToken += 1
      set({
        pipelineId: pipeline_id,
        directorProjectId: state.directorProjectId || pipeline_id,
        directorSourcePipelineId: pipeline_id,
        pipelineStatus: null,
        pipelinePolling: true,
        directorStep: 'plan',
        directorLoading: true,
        directorError: null,
      })
      get().pollPipelineStatus()
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Pipeline failed to start'
      set({ directorError: msg, directorQueueLoading: false })
    }
  },

  continuePipeline: async (updates) => {
    const pid = get().pipelineId
    if (!pid) return
    try {
      await api.continuePipeline(pid, updates)
      set({ directorLoading: true })
    } catch (e) {
      console.error('Failed to continue pipeline:', e)
    }
  },

  stopPipeline: async () => {
    const pid = get().pipelineId
    if (!pid) return
    try {
      await api.stopPipeline(pid)
      _directorPipelinePollToken += 1
      set({ pipelineId: null, pipelineStatus: null, pipelinePolling: false, directorLoading: false })
    } catch (e) {
      console.error('Failed to stop pipeline:', e)
    }
  },

  pollPipelineStatus: () => {
    const pid = get().pipelineId
    if (!pid) return
    const pollToken = ++_directorPipelinePollToken

    const poll = async () => {
      if (
        pollToken !== _directorPipelinePollToken
        || !get().pipelinePolling
        || get().pipelineId !== pid
      ) return

      try {
        const status = await api.fetchPipelineStatus(pid)
        if (pollToken !== _directorPipelinePollToken || get().pipelineId !== pid) return
        set({
          pipelineStatus: status,
          directorLoadingMessage: status.progress?.message || null,
        })

        // Director creates its render jobs after planning, so the initial
        // startup restore cannot see it. Recover active jobs while rendering
        // until a matching child appears; coalesced restores avoid duplicate
        // polling timers if startup recovery is already in progress.
        if (status.status === 'running' && (status.phase === 'generating_images' || status.phase === 'generating_video')) {
          const hasActiveChild = get().jobs.some(job => isDirectorRenderChild(job, pid, status))
          if (!hasActiveChild) {
            await get().reconnectJobs()
            if (pollToken !== _directorPipelinePollToken || get().pipelineId !== pid) return
          }
        }

        // Sync the backend's model-adapted plan, not just an initially empty
        // UI. H3 can split broad 20-30s music sections into additional native
        // <=14.4s shots after the browser has already populated its draft
        // timeline. The old empty-only guard left those stale durations and
        // prompts visible even though the worker queued the shorter plan.
        // Once the editor reaches review_video, however, its controls are a
        // draft for the *next* immutable revision. Polling the active revision
        // must not overwrite prompt or scene-image edits the user is making
        // while that render continues in the background.
        const preserveNextRevisionDraft = get().directorStep === 'review_video'
        const currentPlans = get().directorClipPlans
        const currentTimeline = get().directorPlannedClips
        const plansChanged = Boolean(status.clip_plans?.length) && (
          currentPlans.length !== status.clip_plans.length
          || status.clip_plans.some((plan, index) => (
            plan.video_prompt !== currentPlans[index]?.video_prompt
            || plan.image_prompt !== currentPlans[index]?.image_prompt
          ))
        )
        const timelineChanged = Boolean(status.planned_clips?.length) && (
          currentTimeline.length !== status.planned_clips!.length
          || status.planned_clips!.some((clip, index) => (
            clip.start !== currentTimeline[index]?.start
            || clip.end !== currentTimeline[index]?.end
            || clip.duration_frames !== currentTimeline[index]?.duration_frames
          ))
        )
        if (!preserveNextRevisionDraft && (plansChanged || timelineChanged)) {
          set({
            ...(plansChanged ? { directorClipPlans: status.clip_plans } : {}),
            ...(timelineChanged ? { directorPlannedClips: status.planned_clips! } : {}),
            ...(!currentPlans.length && plansChanged ? { directorStep: 'review' as const } : {}),
          })
        }

        if (!preserveNextRevisionDraft && status.clip_images?.length) {
          // Strip empty filenames — those are failed-shot sentinels from the
          // pipeline (clip_images.append("") on exception). If we keep them,
          // downstream <img src={getFileUrl("")} /> hits /api/v1/file/ which
          // can resolve to a stale cached file rather than nothing, producing
          // the "same unrelated image over and over" symptom users see when
          // image gen fails (e.g. incompatible LoRA architecture).
          // clipIndex is captured BEFORE filtering so it stays aligned to
          // the original clip plan position even when failed shots drop out.
          const images = status.clip_images
            .map((filename, i) => ({
              clipIndex: i,
              prompt: status.clip_plans?.[i]?.image_prompt || '',
              file: null as unknown as File,
              filename,
            }))
            .filter(img => img.filename && img.filename.length > 0)
          set({ directorClipImages: images })
        }

        // Handle phase transitions
        if (status.phase === 'polishing_prompts') {
          set({
            directorImageGenProgress: {
              current: status.progress.current,
              total: status.progress.total,
              currentClipLabel: status.progress.message || 'Polishing prompts (3rd pass)...',
              status: 'generating',
            },
          })
        } else if (status.phase === 'generating_images') {
          set({
            directorStep: 'generate_images',
            directorImageGenProgress: {
              current: status.progress.current,
              total: status.progress.total,
              currentClipLabel: status.progress.message,
              status: 'generating',
            },
          })
          // Refresh media feed to show new images as they're generated
          get().refreshOutputs()
        } else if (status.phase === 'preparing_video') {
          // H3 prompt-only/direct-reference projects intentionally skip the
          // image review stage and proceed straight to video rendering.
          set({
            directorStep: 'review_video',
            directorImageGenProgress: null,
          })
        } else if (status.phase === 'generating_video') {
          set({ directorStep: 'review_video' })
          // Refresh media feed to show new video clips as they complete
          get().refreshOutputs()
        }

        // Handle LLM streaming
        if (status.llm_streaming) {
          set({ llmStreamDone: false })
        }

        // Handle pause
        if (status.status === 'paused') {
          set({ directorLoading: false })
          if (status.pause_reason === 'review_prompts') {
            set({ directorStep: 'review' })
          } else if (status.pause_reason === 'review_images') {
            set({ directorStep: 'review_video' })
          }
        }

        // Handle completion
        if (status.status === 'completed') {
          set({
            pipelinePolling: false,
            directorLoading: false,
            directorLoadingMessage: null,
            directorStep: 'review_video',
          })
          get().loadOutputs()
          return  // Stop polling
        }

        // Handle failure
        if (status.status === 'failed' || status.status === 'cancelled') {
          set({
            pipelinePolling: false,
            directorLoading: false,
            directorLoadingMessage: null,
            directorError: status.error || 'Pipeline stopped',
          })
          return  // Stop polling
        }

      } catch (e) {
        console.error('Pipeline poll error:', e)
      }

      // Continue polling
      if (pollToken === _directorPipelinePollToken && get().pipelinePolling) {
        setTimeout(poll, 2000)
      }
    }

    setTimeout(poll, 1000)
  },
}))
