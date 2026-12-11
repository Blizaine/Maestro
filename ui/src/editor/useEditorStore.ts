import { create } from 'zustand'
import * as api from '../api/client'
import { useStore } from '../stores/useStore'
import { WORKSPACE_RELOCATED_EVENT, rebaseWorkspaceName, rebaseWorkspaceUrl } from '../lib/workspaceTree'
import type {
  EditorAIReturnMode,
  EditorAIRoundTripTool,
  EditorAsset,
  EditorCanvas,
  EditorExportRecord,
  EditorExportSettings,
  EditorGraphicLayout,
  EditorMarker,
  EditorMediaProbe,
  EditorOperationSourceSnapshot,
  EditorProject,
  EditorProjectSummary,
  EditorTimelineItem,
  EditorTrack,
  EditorTrackType,
  GenerationJob,
  PipelineClipState,
  PipelineListItem,
  SavedPipelineState,
} from '../types'
import {
  canPlaceEditorItem,
  closestAvailableEditorStart,
  editorExportDimensions,
  editorExportFps,
  nextEditorItemStart,
  previousEditorItemEnd,
} from './editorUtils'
import { DEFAULT_EDITOR_FONT } from './editorFonts'
import { flashvsrScale } from '../lib/flashvsr'
import { invalidateEditorMediaPreview } from './editorMediaPreview'
import { applyEditorEditOperation, type EditorEditOperation } from './editorEditOperations'
import { previewEditorAutoEdit, type EditorAutoProposal } from './editorAutoEdit'
import { insertAnimatedTitle, type TitleBackground } from './editorAnimatedTitles'
import { createEditorGraphic } from './editorGraphics'

const HISTORY_LIMIT = 60
const MIN_ITEM_DURATION = 1 / 30
const ROUND_TRIP_STORAGE_KEY = 'maestro-editor-ai-round-trip-v1'
const DIRECTOR_VIDEO_EXTENSIONS = ['.mp4', '.webm', '.mkv', '.mov']
let initializeSequence = 0

export type EditorMobilePanel = 'media' | 'timeline' | 'inspector' | 'projects'

interface EditorClipboard {
  entries: Array<{
    item: EditorTimelineItem
    trackType: EditorTrackType
    trackId: string
    asset?: EditorAsset
  }>
  anchorStart: number
}

export type EditorAIRoundTripStatus = 'armed' | 'queued' | 'running' | 'completed' | 'failed'

export interface EditorAIRoundTrip {
  id: string
  clientSubmissionId: string
  projectId: string
  projectRevision?: number
  projectSignature: string
  workspace: string
  itemId: string
  itemName: string
  sourceSnapshot: EditorOperationSourceSnapshot
  sourceRange: { start: number; end: number }
  tool: EditorAIRoundTripTool
  returnMode: EditorAIReturnMode
  status: EditorAIRoundTripStatus
  claimedJobId?: string
  outputFile?: string
  reviewRequired?: boolean
  error?: string
  createdAt: number
}

interface EditorState {
  workspace: string
  project: EditorProject | null
  projects: EditorProjectSummary[]
  library: EditorAsset[]
  libraryWorkspaces: string[]
  directorRuns: PipelineListItem[]
  directorImportingId: string | null
  directorRerunItemId: string | null
  directorRerunErrors: Record<string, { projectId: string; message: string }>
  loading: boolean
  saving: boolean
  dirty: boolean
  error: string | null
  selectedItemId: string | null
  selectedItemIds: string[]
  selectedTrackId: string | null
  playhead: number
  playing: boolean
  pixelsPerSecond: number
  snapping: boolean
  ripple: boolean
  history: EditorProject[]
  future: EditorProject[]
  clipboard: EditorClipboard | null
  roundTrip: EditorAIRoundTrip | null
  aiWorkspaceOpen: boolean
  mobilePanel: EditorMobilePanel
  exportJobId: string | null
  exportProgress: number

  initialize: (workspace: string) => Promise<void>
  refreshProjects: () => Promise<void>
  refreshLibrary: () => Promise<void>
  createProject: (name?: string, canvas?: Partial<EditorCanvas>) => Promise<void>
  duplicateProject: () => Promise<void>
  loadProject: (projectId: string, options?: { discardUnsaved?: boolean }) => Promise<void>
  auditProjectMedia: () => Promise<void>
  saveProject: () => Promise<EditorProject | null>
  deleteProject: (projectId: string) => Promise<void>
  renameProject: (name: string) => void
  setCanvas: (patch: Partial<EditorCanvas>) => void
  setExportSettings: (patch: Partial<EditorExportSettings>) => void

  uploadMedia: (file: File, trackId?: string) => Promise<void>
  relinkMedia: (assetId: string, file: File) => Promise<void>
  addMedia: (asset: EditorAsset, at?: number, trackId?: string, range?: { sourceIn: number; sourceOut: number }) => Promise<void>
  importDirectorRun: (pipelineId: string, at?: number) => Promise<void>
  setDirectorDraftPrompt: (itemId: string, prompt: string) => void
  clearDirectorRerunError: (itemId: string) => void
  rerunDirectorClip: (itemId: string, prompt?: string) => Promise<void>
  addTitle: (at?: number, trackId?: string) => void
  addGraphicOverlay: (layout?: EditorGraphicLayout, at?: number, trackId?: string) => void
  addAnimatedTitle: (asset: EditorAsset, options: { id: string; projectId: string; workspace: string; at: number; text: string; keepAudio: boolean; background?: TitleBackground }) => boolean
  addTrack: (type: EditorTrackType) => void
  renameTrack: (trackId: string, name: string) => void
  setTrackVolume: (trackId: string, volume: number) => void
  setTrackZIndex: (trackId: string, zIndex: number) => void
  toggleTrackMute: (trackId: string) => void
  toggleTrackLock: (trackId: string) => void
  removeTrack: (trackId: string) => void

  selectItem: (itemId: string | null, trackId?: string | null, additive?: boolean) => void
  selectItems: (itemIds: string[], primaryItemId?: string | null, trackId?: string | null) => void
  setPlayhead: (seconds: number) => void
  setPlaying: (playing: boolean) => void
  setPixelsPerSecond: (value: number) => void
  setSnapping: (enabled: boolean) => void
  setRipple: (enabled: boolean) => void
  setMobilePanel: (panel: EditorMobilePanel) => void
  setAIWorkspaceOpen: (open: boolean) => void
  updateItem: (itemId: string, patch: Partial<EditorTimelineItem>) => void
  executeEditOperations: (operations: EditorEditOperation[]) => boolean
  applyAutoEditProposal: (proposal: EditorAutoProposal, actionIds: string[]) => boolean
  moveItem: (itemId: string, start: number, trackId?: string) => void
  trimItem: (itemId: string, edge: 'start' | 'end', time: number) => void
  splitSelected: () => void
  duplicateSelected: () => void
  copySelected: () => void
  cutSelected: () => void
  pasteClipboard: () => void
  detachSelectedAudio: () => void
  linkSelected: () => void
  unlinkSelected: () => void
  setActiveTake: (itemId: string, assetId: string) => void
  addMarker: (time?: number) => void
  updateMarker: (markerId: string, patch: Partial<EditorMarker>) => void
  removeMarker: (markerId: string) => void
  beginAIRoundTrip: (tool: EditorAIRoundTripTool, returnMode: EditorAIReturnMode) => Promise<void>
  cancelAIRoundTrip: () => void
  completeAIRoundTrip: (outputFile: string) => Promise<void>
  deleteSelected: () => void
  jumpToEdit: (direction: -1 | 1) => void
  undo: () => void
  redo: () => void
  exportProject: (mode?: 'now' | 'queue', options?: { itemIds: string[]; format: 'prores4444' }) => Promise<void>
}

function cloneProject(project: EditorProject): EditorProject {
  return typeof structuredClone === 'function'
    ? structuredClone(project)
    : JSON.parse(JSON.stringify(project)) as EditorProject
}

function cloneTimelineItem(
  item: EditorTimelineItem,
  patch: Partial<EditorTimelineItem> = {},
): EditorTimelineItem {
  const hasStylePatch = Object.prototype.hasOwnProperty.call(patch, 'style')
  const takeIds = patch.take_asset_ids ?? item.take_asset_ids
  const takeStates = patch.take_states ?? item.take_states
  const aiHistory = patch.ai_history ?? item.ai_history
  const director = patch.director ?? item.director
  return {
    ...item,
    ...patch,
    transform: { ...item.transform, ...(patch.transform || {}) },
    style: hasStylePatch
      ? patch.style ? { ...patch.style } : undefined
      : item.style
        ? { ...item.style }
        : undefined,
    take_asset_ids: takeIds ? [...takeIds] : undefined,
    take_states: takeStates
      ? Object.fromEntries(Object.entries(takeStates).map(([assetId, state]) => [assetId, { ...state }]))
      : undefined,
    ai_history: aiHistory ? aiHistory.map(entry => ({ ...entry })) : undefined,
    director: director
      ? {
          ...director,
          window_prompts: director.window_prompts ? [...director.window_prompts] : undefined,
        }
      : undefined,
  }
}

function newId(prefix: string): string {
  const random = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID().replace(/-/g, '').slice(0, 16)
    : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`
  return `${prefix}-${random}`
}

function nextProjectVersionName(name: string, projects: EditorProjectSummary[]): string {
  const parsed = name.match(/^(.*?)(?:\s+v(\d+))$/i)
  const baseName = (parsed?.[1] || name).trim() || 'Untitled edit'
  let highest = parsed ? Number(parsed[2]) : 1
  projects.forEach(project => {
    const candidate = project.name.match(/^(.*?)(?:\s+v(\d+))$/i)
    if (!candidate || candidate[1].trim().toLocaleLowerCase() !== baseName.toLocaleLowerCase()) return
    highest = Math.max(highest, Number(candidate[2]))
  })
  return `${baseName} v${highest + 1}`.slice(0, 120)
}

function projectDuration(project: EditorProject | null): number {
  if (!project) return 0
  return project.tracks.reduce((maximum, track) => (
    track.items.reduce((trackMaximum, item) => (
      item.disabled ? trackMaximum : Math.max(trackMaximum, item.start + item.duration)
    ), maximum)
  ), 0)
}

function itemLocation(project: EditorProject, itemId: string): {
  track: EditorTrack
  item: EditorTimelineItem
  trackIndex: number
  itemIndex: number
} | null {
  for (let trackIndex = 0; trackIndex < project.tracks.length; trackIndex += 1) {
    const track = project.tracks[trackIndex]
    const itemIndex = track.items.findIndex(item => item.id === itemId)
    if (itemIndex >= 0) return { track, item: track.items[itemIndex], trackIndex, itemIndex }
  }
  return null
}

function editorOperationSourceSnapshot(
  project: EditorProject,
  itemId: string,
): EditorOperationSourceSnapshot | null {
  const located = itemLocation(project, itemId)
  const asset = located?.item.asset_id ? project.assets[located.item.asset_id] : null
  if (!located || !asset || located.track.type !== 'video' || asset.type !== 'video') return null
  return {
    item_id: located.item.id,
    track_id: located.track.id,
    track_type: located.track.type,
    asset_id: asset.id,
    asset_name: asset.name,
    asset_path: asset.path || asset.name,
    start: located.item.start,
    duration: located.item.duration,
    source_in: located.item.source_in,
    speed: located.item.speed,
  }
}

function editorOperationSourceMatches(
  expected: EditorOperationSourceSnapshot,
  current: EditorOperationSourceSnapshot | null,
): boolean {
  if (!current) return false
  const stringKeys: Array<keyof EditorOperationSourceSnapshot> = [
    'item_id', 'asset_id', 'asset_name', 'asset_path',
  ]
  if (stringKeys.some(key => expected[key] !== current[key])) return false
  const numberKeys: Array<keyof EditorOperationSourceSnapshot> = [
    'duration', 'source_in', 'speed',
  ]
  return numberKeys.every(key => (
    typeof expected[key] === 'number'
    && typeof current[key] === 'number'
    && Math.abs(expected[key] as number - (current[key] as number)) <= 1e-6
  ))
}

function editorProjectSignature(project: EditorProject): string {
  const content = JSON.stringify({
    id: project.id,
    workspace: project.workspace,
    canvas: project.canvas,
    assets: project.assets,
    tracks: project.tracks,
    markers: project.markers,
    export: project.export,
  })
  let hash = 2166136261
  for (let index = 0; index < content.length; index += 1) {
    hash = Math.imul(hash ^ content.charCodeAt(index), 16777619)
  }
  return `${content.length}-${(hash >>> 0).toString(36)}`
}

const SAVED_EDITOR_PROJECT_LIMIT = 100
const savedEditorProjectSnapshots = new Map<string, { revision: number; signature: string }>()

function editorSavedProjectSignature(project: EditorProject): string {
  // `missing` is an audited availability flag, not an edit. Revision,
  // updated_at, and exports are deliberately excluded because export history
  // writes those fields without changing the timeline document.
  const assets = Object.fromEntries(Object.entries(project.assets).map(([id, asset]) => {
    const content = Object.fromEntries(Object.entries(asset).filter(([key]) => key !== 'missing'))
    return [id, content]
  }))
  const content = JSON.stringify({
    id: project.id,
    workspace: project.workspace,
    name: project.name,
    created_at: project.created_at,
    canvas: project.canvas,
    assets,
    tracks: project.tracks,
    markers: project.markers,
    export: project.export,
  })
  let hash = 2166136261
  for (let index = 0; index < content.length; index += 1) {
    hash = Math.imul(hash ^ content.charCodeAt(index), 16777619)
  }
  return `${content.length}-${(hash >>> 0).toString(36)}`
}

function savedEditorProjectKey(project: Pick<EditorProject, 'id' | 'workspace'>): string {
  return `${project.workspace}\u0000${project.id}`
}

function rememberSavedEditorProject(project: EditorProject): void {
  const key = savedEditorProjectKey(project)
  const revision = project.revision || 0
  const existing = savedEditorProjectSnapshots.get(key)
  if (existing && existing.revision > revision) return
  savedEditorProjectSnapshots.delete(key)
  savedEditorProjectSnapshots.set(key, {
    revision,
    signature: editorSavedProjectSignature(project),
  })
  while (savedEditorProjectSnapshots.size > SAVED_EDITOR_PROJECT_LIMIT) {
    const oldest = savedEditorProjectSnapshots.keys().next().value
    if (oldest === undefined) break
    savedEditorProjectSnapshots.delete(oldest)
  }
}

function getSavedEditorProjectSnapshot(project: Pick<EditorProject, 'id' | 'workspace'>) {
  return savedEditorProjectSnapshots.get(savedEditorProjectKey(project))
}

function uniqueItemIds(values: Iterable<string>): string[] {
  return Array.from(new Set(Array.from(values).filter(Boolean)))
}

function linkedEditorItemIds(project: EditorProject, seedIds: Iterable<string>): string[] {
  const ids = new Set(seedIds)
  const groups = new Set<string>()
  project.tracks.forEach(track => track.items.forEach(item => {
    if (ids.has(item.id) && item.link_group_id) groups.add(item.link_group_id)
  }))
  if (groups.size > 0) {
    project.tracks.forEach(track => track.items.forEach(item => {
      if (item.link_group_id && groups.has(item.link_group_id)) ids.add(item.id)
    }))
  }
  return uniqueItemIds(ids)
}

function selectedEditorItemIds(state: Pick<EditorState, 'project' | 'selectedItemId' | 'selectedItemIds'>): string[] {
  if (!state.project) return []
  const seeds = state.selectedItemIds.length > 0
    ? state.selectedItemIds
    : state.selectedItemId
      ? [state.selectedItemId]
      : []
  return linkedEditorItemIds(state.project, seeds)
}

function persistRoundTrip(value: EditorAIRoundTrip | null): void {
  if (typeof window === 'undefined') return
  try {
    if (value) window.sessionStorage.setItem(ROUND_TRIP_STORAGE_KEY, JSON.stringify(value))
    else window.sessionStorage.removeItem(ROUND_TRIP_STORAGE_KEY)
  } catch { /* Session persistence is helpful, never required. */ }
}

function restoreRoundTrip(): EditorAIRoundTrip | null {
  if (typeof window === 'undefined') return null
  try {
    const raw = window.sessionStorage.getItem(ROUND_TRIP_STORAGE_KEY)
    if (!raw) return null
    const value = JSON.parse(raw) as EditorAIRoundTrip
    if (
      !value?.id
      || !value.clientSubmissionId
      || !value.projectId
      || !value.itemId
      || !value.tool
      || !value.sourceSnapshot
      || !value.sourceRange
      || !value.projectSignature
    ) {
      window.sessionStorage.removeItem(ROUND_TRIP_STORAGE_KEY)
      return null
    }
    return value
  } catch {
    return null
  }
}

function clampItemToSource(project: EditorProject, item: EditorTimelineItem): void {
  const asset = item.asset_id ? project.assets[item.asset_id] : undefined
  if (!asset || asset.type === 'image' || asset.duration <= 0) return
  const speed = Math.max(0.1, item.speed || 1)
  const latestSourceIn = Math.max(0, asset.duration - MIN_ITEM_DURATION * speed)
  item.source_in = Math.max(0, Math.min(latestSourceIn, item.source_in || 0))
  const maximumDuration = Math.max(MIN_ITEM_DURATION, (asset.duration - item.source_in) / speed)
  item.duration = Math.max(MIN_ITEM_DURATION, Math.min(item.duration, maximumDuration))
}

function commitProject(
  set: (patch: Partial<EditorState> | ((state: EditorState) => Partial<EditorState>)) => void,
  get: () => EditorState,
  updater: (project: EditorProject) => void,
): void {
  const current = get().project
  if (!current) return
  // Projects are immutable snapshots; sharing the prior snapshot avoids a
  // second full-project clone for every edit while keeping undo independent.
  const before = current
  const next = cloneProject(current)
  updater(next)
  next.updated_at = Date.now() / 1000
  set(state => ({
    project: next,
    dirty: true,
    history: [...state.history, before].slice(-HISTORY_LIMIT),
    future: [],
    error: null,
  }))
}

function libraryAssetFromOutput(
  output: api.ApiOutput,
  origin: EditorAsset['origin'],
  workspace?: string,
): EditorAsset {
  const assetWorkspace = origin === 'upload'
    ? '__uploads__'
    : output.workspace || workspace
  return {
    id: newId('library'),
    name: output.name,
    type: output.type,
    origin,
    workspace: assetWorkspace,
    favorite: Boolean(output.favorite),
    url: origin === 'upload'
      ? api.getUploadUrl(output.name)
      : api.getFileUrl(output.name, assetWorkspace),
    duration: 0,
    width: 0,
    height: 0,
    fps: 0,
    has_audio: output.type === 'audio' || output.type === 'video',
    size: output.size,
    created_at: output.created_at,
  }
}

function pathLeaf(path: string): string {
  return path.replace(/\\/g, '/').split('/').filter(Boolean).at(-1) || path
}

function isDirectorVideoFilename(filename: unknown): filename is string {
  if (typeof filename !== 'string') return false
  const lower = filename.toLowerCase()
  return DIRECTOR_VIDEO_EXTENSIONS.some(extension => lower.endsWith(extension))
}

function plannedDirectorClipDuration(clip: PipelineClipState): number {
  const planned = clip.planned_clip
  const duration = Number(planned?.end || 0) - Number(planned?.start || 0)
  if (Number.isFinite(duration) && duration > 0) return duration
  const frameDuration = Number(planned?.duration_frames || 0)
  return Number.isFinite(frameDuration) && frameDuration > 0 ? frameDuration / 24 : 0
}

function directorRunLabel(state: SavedPipelineState): string {
  const description = (state.scene_description || '').replace(/\s+/g, ' ').trim()
  return (description || `Director ${state.pipeline_id}`).slice(0, 54)
}

function directorMasterAudio(
  state: SavedPipelineState,
  clipWorkspace: string,
): EditorAsset | null {
  if (state.pipeline_type !== 'music_video') return null
  const manifest = state.asset_manifest?.audio_path
  const entry = manifest && typeof manifest === 'object'
    ? manifest as Record<string, unknown>
    : null
  const snapshotPath = typeof state._params_snapshot?.audio_path === 'string'
    ? state._params_snapshot.audio_path
    : ''
  const path = typeof entry?.path === 'string' ? entry.path : snapshotPath
  if (!path) return null
  const servePath = typeof entry?.serve_path === 'string'
    ? entry.serve_path
    : pathLeaf(path)
  const normalizedPath = path.replace(/\\/g, '/').toLowerCase()
  const isUpload = !entry && normalizedPath.includes('/uploads/')
  const workspace = state.workspace || clipWorkspace
  return {
    id: newId('library'),
    name: pathLeaf(path),
    type: 'audio',
    origin: isUpload ? 'upload' : 'project',
    workspace: isUpload ? '__uploads__' : workspace,
    path,
    url: isUpload
      ? api.getUploadUrl(pathLeaf(path))
      : api.getFileUrl(servePath, workspace),
    duration: 0,
    width: 0,
    height: 0,
    fps: 0,
    has_audio: true,
  }
}

function bestTrack(
  project: EditorProject,
  type: EditorTrackType,
  preferredTrackId?: string,
): EditorTrack {
  const preferred = preferredTrackId
    ? project.tracks.find(track => (
        track.id === preferredTrackId && track.type === type && !track.locked
      ))
    : undefined
  if (preferred) return preferred
  const existing = project.tracks.find(track => track.type === type && !track.locked)
  if (existing) return existing
  const sameType = project.tracks.filter(candidate => candidate.type === type)
  const topLayer = sameType.reduce(
    (maximum, candidate) => Math.max(maximum, candidate.z_index),
    type === 'text' ? 9 : -1,
  )
  const track: EditorTrack = {
    id: newId(type),
    name: type === 'video' ? 'Video' : type === 'audio' ? 'Audio' : 'Titles',
    type,
    z_index: topLayer + 1,
    muted: false,
    locked: false,
    volume: 1,
    items: [],
  }
  project.tracks.push(track)
  return track
}

function mediaTypeFromProbe(probe: EditorMediaProbe): EditorAsset['type'] {
  return probe.type === 'image' ? 'image' : probe.type === 'audio' ? 'audio' : 'video'
}

function trackEditorJob(
  jobId: string,
  initialStatus: api.ApiJobStatus['status'],
  onProgress: (progress: number) => void,
  onFinish: (status: api.ApiJobStatus) => void,
): void {
  const editorJob: GenerationJob = {
    id: jobId,
    kind: 'editor_export',
    status: initialStatus,
    progress: 0,
    step: 0,
    totalSteps: 0,
    phase: initialStatus === 'held' ? 'Held' : 'Queued',
    message: initialStatus === 'held' ? 'Editor export held' : 'Editor export queued',
    outputFiles: [],
    error: null,
    oomInfo: null,
  }
  useStore.setState(state => ({
    jobs: [editorJob, ...state.jobs.filter(job => job.id !== jobId)],
    isGenerating: state.isGenerating || initialStatus !== 'held',
  }))
  const timer = window.setInterval(async () => {
    try {
      const status = await api.fetchJobStatus(jobId)
      const progress = Math.max(0, Math.min(1, status.progress / 100))
      onProgress(progress)
      useStore.setState(state => ({
        jobs: state.jobs.map(job => job.id === jobId ? {
          ...job,
          kind: status.kind || 'editor_export',
          status: status.status,
          progress,
          step: status.step,
          totalSteps: status.total_steps,
          phase: status.phase,
          message: status.message,
          outputFiles: status.output_files,
          error: status.error,
        } : job),
      }))
      if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
        window.clearInterval(timer)
        onFinish(status)
        window.setTimeout(() => {
          useStore.setState(state => {
            const jobs = state.jobs.filter(job => job.id !== jobId)
            return {
              jobs,
              isGenerating: jobs.some(job => job.status === 'queued' || job.status === 'running'),
            }
          })
        }, status.status === 'completed' ? 1200 : 5000)
        if (status.status === 'completed') void useStore.getState().loadOutputs()
      }
    } catch (error) {
      window.clearInterval(timer)
      const message = error instanceof Error ? error.message : 'Editor export disconnected'
      onFinish({
        job_id: jobId,
        kind: 'editor_export',
        status: 'failed',
        progress: 0,
        step: 0,
        total_steps: 0,
        phase: 'Disconnected',
        message,
        output_files: [],
        error: message,
      })
      useStore.setState(state => ({
        jobs: state.jobs.map(job => job.id === jobId ? {
          ...job,
          status: 'failed',
          phase: 'Disconnected',
          message,
          error: message,
        } : job),
      }))
      window.setTimeout(() => {
        useStore.setState(state => {
          const jobs = state.jobs.filter(job => job.id !== jobId)
          return {
            jobs,
            isGenerating: jobs.some(job => job.status === 'queued' || job.status === 'running'),
          }
        })
      }, 5000)
    }
  }, 1500)
}

export const useEditorStore = create<EditorState>((set, get) => ({
  workspace: 'default',
  project: null,
  projects: [],
  library: [],
  libraryWorkspaces: [],
  directorRuns: [],
  directorImportingId: null,
  directorRerunItemId: null,
  directorRerunErrors: {},
  loading: false,
  saving: false,
  dirty: false,
  error: null,
  selectedItemId: null,
  selectedItemIds: [],
  selectedTrackId: null,
  playhead: 0,
  playing: false,
  pixelsPerSecond: 54,
  snapping: true,
  ripple: false,
  history: [],
  future: [],
  clipboard: null,
  roundTrip: restoreRoundTrip(),
  aiWorkspaceOpen: false,
  mobilePanel: 'timeline',
  exportJobId: null,
  exportProgress: 0,

  initialize: async (workspace) => {
    const requestSequence = ++initializeSequence
    const existing = get().project
    if (existing && existing.workspace !== workspace && get().dirty) {
      if (get().saving) {
        set({ error: 'A project save is still in progress. Wait for it to finish before switching workspaces.' })
        return
      }
      const saved = await get().saveProject()
      if (!saved || get().dirty || get().project?.id !== existing.id) {
        const reason = get().error
        set({ error: reason
          ? `${reason} Your edits remain open; save them successfully before switching workspaces.`
          : 'Your edits remain open; save them successfully before switching workspaces.' })
        return
      }
    }
    if (requestSequence !== initializeSequence) return
    set({ loading: true, workspace, error: null, playing: false })
    try {
      const { projects } = await api.fetchEditorProjects(workspace)
      if (requestSequence !== initializeSequence) return
      let project: EditorProject
      const current = get().project
      if (current?.workspace === workspace) {
        project = current
      } else if (projects[0]) {
        project = await api.fetchEditorProject(projects[0].id, workspace)
      } else {
        project = await api.createEditorProject({ workspace, name: 'Untitled edit' })
      }
      if (requestSequence !== initializeSequence) return
      if (current?.workspace !== workspace || !get().dirty) {
        rememberSavedEditorProject(project)
      }
      set({
        project,
        projects: projects.some(summary => summary.id === project.id)
          ? projects
          : [{
              id: project.id,
              name: project.name,
              workspace: project.workspace,
              created_at: project.created_at,
              updated_at: project.updated_at,
              duration: projectDuration(project),
              asset_count: Object.keys(project.assets).length,
            }, ...projects],
        loading: false,
        dirty: false,
        history: [],
        future: [],
        clipboard: null,
        selectedItemId: null,
        selectedItemIds: [],
        selectedTrackId: null,
        playhead: 0,
      })
      await get().auditProjectMedia()
      await get().refreshLibrary()
      startRoundTripReconciliation()
    } catch (error) {
      if (requestSequence === initializeSequence) {
        set({ loading: false, error: error instanceof Error ? error.message : 'Editor failed to open' })
      }
    }
  },

  refreshProjects: async () => {
    try {
      const { projects } = await api.fetchEditorProjects(get().workspace)
      set({ projects })
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Unable to load Editor projects' })
    }
  },

  refreshLibrary: async () => {
    try {
      const workspaceResponse = await api.fetchWorkspaces()
      const workspaceNames = Array.from(new Set([
        get().workspace,
        ...workspaceResponse.workspaces.map(workspace => workspace.name),
      ]))
      const [workspaceResults, uploads, directorResponse] = await Promise.all([
        Promise.all(workspaceNames.map(async workspace => ({
          workspace,
          result: await api.fetchOutputs(0, 0, { workspace }),
        }))),
        api.fetchOutputs(0, 0, { workspace: '__uploads__' }),
        api.fetchPipelineList().catch(() => ({ pipelines: [] })),
      ])
      const seen = new Set<string>()
      const friendlyNames = new Map(
        Object.values(get().project?.assets || {}).flatMap(asset => (
          asset.display_name ? [[`${asset.workspace || asset.origin}:${asset.name}`, asset.display_name] as const] : []
        )),
      )
      const library = [
        ...workspaceResults.flatMap(({ workspace, result }) => (
          result.outputs.map(output => libraryAssetFromOutput(output, 'output', workspace))
        )),
        ...uploads.outputs.map(output => libraryAssetFromOutput(output, 'upload', '__uploads__')),
      ].filter(asset => {
        const key = `${asset.workspace || asset.origin}:${asset.name}`
        if (seen.has(key)) return false
        seen.add(key)
        return true
      }).map(asset => ({
        ...asset,
        display_name: friendlyNames.get(`${asset.workspace || asset.origin}:${asset.name}`),
      })).sort((a, b) => (b.created_at || 0) - (a.created_at || 0))
      set({
        library,
        libraryWorkspaces: workspaceNames,
        directorRuns: directorResponse.pipelines,
      })
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Unable to load media' })
    }
  },

  createProject: async (name = 'Untitled edit', canvas) => {
    const current = get()
    if (current.saving) {
      set({ error: 'A project save is still in progress. Wait for it to finish before creating a project.' })
      return
    }
    if (current.dirty) {
      const saved = await get().saveProject()
      if (!saved || get().dirty || get().project?.id !== current.project?.id) {
        const reason = get().error
        set({ error: reason
          ? `${reason} Your edits remain open; save them successfully before creating a project.`
          : 'Your edits remain open; save them successfully before creating a project.' })
        return
      }
    }
    set({ loading: true, error: null, playing: false })
    try {
      const project = await api.createEditorProject({ workspace: get().workspace, name, canvas })
      rememberSavedEditorProject(project)
      set({
        project,
        loading: false,
        dirty: false,
        history: [],
        future: [],
        clipboard: null,
        selectedItemId: null,
        selectedItemIds: [],
        selectedTrackId: null,
        playhead: 0,
      })
      await get().auditProjectMedia()
      await get().refreshProjects()
    } catch (error) {
      set({ loading: false, error: error instanceof Error ? error.message : 'Unable to create project' })
    }
  },

  duplicateProject: async () => {
    const source = get().project
    if (!source) {
      set({ error: 'Open a project before creating a version.' })
      return
    }
    set({ loading: true, error: null, playing: false })
    try {
      const now = Date.now() / 1000
      const copy = cloneProject(source)
      copy.id = newId('project')
      copy.name = nextProjectVersionName(source.name, get().projects)
      copy.created_at = now
      copy.updated_at = now
      copy.revision = 0
      copy.exports = []
      const project = await api.createEditorProject({
        workspace: source.workspace,
        project: copy,
      })
      rememberSavedEditorProject(project)
      if (get().project !== source) {
        // The new version is based on the immutable snapshot captured at
        // click time. Keep later edits on the original open if they changed
        // while the copy was being written.
        set({ loading: false, error: 'Created a version from the saved snapshot. Newer edits remain open in the original project.' })
        await get().refreshProjects()
        return
      }
      set({
        project,
        loading: false,
        dirty: false,
        history: [],
        future: [],
        clipboard: null,
        selectedItemId: null,
        selectedItemIds: [],
        selectedTrackId: null,
        playhead: 0,
      })
      await get().auditProjectMedia()
      await get().refreshProjects()
    } catch (error) {
      set({ loading: false, error: error instanceof Error ? error.message : 'Unable to create project version' })
    }
  },

  loadProject: async (projectId, options) => {
    const current = get()
    if (current.saving) {
      set({ error: 'A project save is still in progress. Wait for it to finish before changing projects.' })
      return
    }
    const discardSameProject = options?.discardUnsaved === true
      && current.project?.id === projectId
    if (current.dirty && !discardSameProject) {
      const saved = await get().saveProject()
      if (!saved || get().dirty || get().project?.id !== current.project?.id) {
        const reason = get().error
        set({ error: reason
          ? `${reason} Your edits remain open. Save successfully or explicitly reload this same project and discard them.`
          : 'Your edits remain open. Save successfully or explicitly reload this same project and discard them.' })
        return
      }
    }
    set({ loading: true, error: null, playing: false })
    try {
      const project = await api.fetchEditorProject(projectId, get().workspace)
      rememberSavedEditorProject(project)
      set({
        project,
        loading: false,
        dirty: false,
        history: [],
        future: [],
        clipboard: null,
        selectedItemId: null,
        selectedItemIds: [],
        selectedTrackId: null,
        playhead: 0,
      })
      await get().auditProjectMedia()
    } catch (error) {
      set({ loading: false, error: error instanceof Error ? error.message : 'Unable to open project' })
    }
  },

  auditProjectMedia: async () => {
    const project = get().project
    if (!project || Object.keys(project.assets).length === 0) return
    try {
      const result = await api.fetchEditorMediaStatus(project)
      if (get().project?.id !== project.id) return
      const availability = new Map(result.assets.map(asset => [asset.asset_id, asset]))
      set(state => {
        if (!state.project || state.project.id !== project.id) return {}
        const assets = Object.fromEntries(Object.entries(state.project.assets).map(([assetId, asset]) => {
          const status = availability.get(assetId)
          return [assetId, {
            ...asset,
            missing: status ? !status.available : true,
            ...(status?.available && status.path ? { path: status.path } : {}),
          }]
        }))
        return { project: { ...state.project, assets } }
      })
    } catch {
      // Availability is a recovery aid. A temporary audit failure must not
      // prevent the project itself from opening.
    }
  },

  saveProject: async () => {
    const project = get().project
    if (!project || get().saving) return project
    set({ saving: true, error: null })
    try {
      const saved = await api.saveEditorProject(project)
      rememberSavedEditorProject(saved)
      let needsFollowUpSave = false
      set(state => {
        if (state.project?.id !== saved.id) return { saving: false }
        if (state.project === project) {
          const assets = Object.fromEntries(Object.entries(saved.assets).map(([assetId, asset]) => [
            assetId,
            {
              ...asset,
              ...(project.assets[assetId]?.missing !== undefined
                ? { missing: project.assets[assetId].missing }
                : {}),
            },
          ]))
          return { project: { ...saved, assets }, saving: false, dirty: false }
        }
        // A newer immutable project snapshot was created while this request
        // was in flight. Keep it and immediately persist that newer state.
        needsFollowUpSave = true
        return { project: { ...state.project, revision: saved.revision }, saving: false, dirty: true }
      })
      await get().refreshProjects()
      if (needsFollowUpSave) return await get().saveProject()
      return saved
    } catch (error) {
      set({ saving: false, error: error instanceof Error ? error.message : 'Unable to save project' })
      return null
    }
  },

  deleteProject: async (projectId) => {
    try {
      await api.deleteEditorProject(projectId, get().workspace)
      const remaining = get().projects.filter(project => project.id !== projectId)
      if (get().project?.id === projectId) {
        // Clear the deleted document before opening its replacement. loadProject
        // normally protects unsaved work, but that would recreate this project.
        set({
          project: null,
          dirty: false,
          history: [],
          future: [],
          clipboard: null,
          selectedItemId: null,
          selectedItemIds: [],
          selectedTrackId: null,
          playhead: 0,
          playing: false,
        })
        if (remaining[0]) await get().loadProject(remaining[0].id)
        else await get().createProject()
      }
      await get().refreshProjects()
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Unable to delete project' })
    }
  },

  renameProject: name => commitProject(set, get, project => {
    project.name = name.trimStart().slice(0, 120) || 'Untitled edit'
  }),
  setCanvas: patch => commitProject(set, get, project => {
    project.canvas = { ...project.canvas, ...patch }
  }),
  setExportSettings: patch => commitProject(set, get, project => {
    project.export = { ...project.export, ...patch }
  }),

  uploadMedia: async (file, preferredTrackId) => {
    set({ error: null })
    try {
      const uploaded = await api.uploadImage(file, { reuseIdentical: true })
      const type: EditorAsset['type'] = file.type.startsWith('audio/')
        ? 'audio'
        : file.type.startsWith('image/')
          ? 'image'
          : 'video'
      const asset: EditorAsset = {
        id: newId('library'),
        name: uploaded.filename,
        display_name: file.name,
        type,
        origin: 'upload',
        workspace: '__uploads__',
        favorite: false,
        path: uploaded.path,
        url: uploaded.url || api.getUploadUrl(uploaded.filename),
        duration: uploaded.duration_seconds || 0,
        width: 0,
        height: 0,
        fps: uploaded.fps || 0,
        has_audio: uploaded.has_audio ?? type !== 'image',
      }
      set(state => ({ library: [asset, ...state.library.filter(item => item.name !== asset.name || item.origin !== 'upload')] }))
      await get().addMedia(asset, undefined, preferredTrackId)
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Media upload failed' })
    }
  },

  relinkMedia: async (assetId, file) => {
    const project = get().project
    const original = project?.assets[assetId]
    if (!project || !original) return
    set({ error: null })
    try {
      const uploaded = await api.uploadImage(file, { reuseIdentical: true })
      const candidate: EditorAsset = {
        ...original,
        id: assetId,
        name: uploaded.filename,
        display_name: file.name,
        origin: 'upload',
        workspace: '__uploads__',
        path: uploaded.path,
        url: uploaded.url || api.getUploadUrl(uploaded.filename),
        duration: uploaded.duration_seconds || original.duration || 0,
        fps: uploaded.fps || original.fps || 0,
        has_audio: uploaded.has_audio ?? original.has_audio,
        missing: false,
      }
      const probe = await api.probeEditorMedia(candidate, project.workspace)
      if (probe.type !== original.type) {
        throw new Error(`Choose another ${original.type} file to relink “${original.name}”.`)
      }
      const replacement: EditorAsset = {
        ...candidate,
        type: probe.type,
        path: probe.path,
        duration: probe.duration,
        width: probe.width,
        height: probe.height,
        fps: probe.fps,
        has_audio: probe.has_audio,
        size: probe.size,
        missing: false,
      }
      commitProject(set, get, next => {
        next.assets[assetId] = replacement
        next.tracks.forEach(track => track.items.forEach(item => {
          if (item.asset_id !== assetId || replacement.type === 'image') return
          const minimum = 1 / Math.max(1, next.canvas.fps)
          item.source_in = Math.min(
            item.source_in,
            Math.max(0, replacement.duration - minimum * item.speed),
          )
          item.duration = Math.max(
            minimum,
            Math.min(item.duration, (replacement.duration - item.source_in) / item.speed),
          )
        }))
      })
      invalidateEditorMediaPreview(assetId)
      set(state => ({
        library: [replacement, ...state.library.filter(asset => (
          asset.name !== replacement.name || asset.origin !== replacement.origin
        ))],
      }))
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Media relink failed' })
    }
  },

  addMedia: async (libraryAsset, at, preferredTrackId, range) => {
    const project = get().project
    if (!project) return
    const destinationProjectId = project.id
    set({ error: null })
    try {
      const probe = await api.probeEditorMedia(libraryAsset, project.workspace)
      if (get().project?.id !== destinationProjectId) return
      let asset = Object.values(project.assets).find(candidate => (
        candidate.origin === libraryAsset.origin && candidate.name === libraryAsset.name
      ))
      const assetId = asset?.id || newId('asset')
      asset = {
        ...libraryAsset,
        id: assetId,
        type: mediaTypeFromProbe(probe),
        path: probe.path,
        duration: probe.duration,
        width: probe.width,
        height: probe.height,
        fps: probe.fps,
        has_audio: probe.has_audio,
        size: probe.size,
      }
      const requestedStart = Math.max(0, at ?? get().playhead)
      let placedStart = requestedStart
      const itemId = newId('clip')
      const finalAsset = asset
      const sourceIn = finalAsset.type === 'image' ? 0 : Math.max(0, range?.sourceIn || 0)
      const sourceOut = range?.sourceOut ?? (finalAsset.type === 'image' ? 5 : finalAsset.duration || 5)
      if (!Number.isFinite(sourceOut) || sourceOut <= sourceIn
        || (finalAsset.type !== 'image' && finalAsset.duration > 0 && sourceOut > finalAsset.duration + 0.001)) {
        throw new Error('The selected In/Out range is outside this source.')
      }
      commitProject(set, get, next => {
        next.assets[assetId] = finalAsset
        const trackType: EditorTrackType = finalAsset.type === 'audio' ? 'audio' : 'video'
        const track = bestTrack(next, trackType, preferredTrackId)
        const duration = Math.max(MIN_ITEM_DURATION, sourceOut - sourceIn)
        placedStart = closestAvailableEditorStart(
          track,
          requestedStart,
          duration,
          undefined,
          true,
        )
        track.items.push({
          id: itemId,
          asset_id: assetId,
          name: finalAsset.display_name || finalAsset.name,
          start: placedStart,
          duration,
          source_in: sourceIn,
          speed: 1,
          volume: 1,
          opacity: 1,
          fit: 'contain',
          transform: { x: 0, y: 0, scale: 1, rotation: 0 },
          fade_in: 0,
          fade_out: 0,
        })
        track.items.sort((a, b) => a.start - b.start)
      })
      const selectedTrack = get().project?.tracks.find(track => track.items.some(item => item.id === itemId))
      set({ selectedItemId: itemId, selectedItemIds: [itemId], selectedTrackId: selectedTrack?.id || null, playhead: placedStart })
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Unable to add media' })
    }
  },

  importDirectorRun: async (pipelineId, at) => {
    const currentProject = get().project
    if (!currentProject || get().directorImportingId) return
    const destinationProjectId = currentProject.id
    const summary = get().directorRuns.find(run => run.id === pipelineId)
    set({ directorImportingId: pipelineId, error: null, playing: false })
    try {
      const state = await api.fetchSavedPipeline(pipelineId)
      if (get().project?.id !== destinationProjectId) {
        throw new Error('The active Editor project changed before the Director import finished.')
      }
      const clips = (state.clips || []).filter(clip => clip && Number.isFinite(clip.index))
      if (clips.length === 0) throw new Error('This Director run has no planned shots to import.')
      const clipWorkspace = summary?.workspace || state.workspace || currentProject.workspace
      const runLabel = directorRunLabel(state)
      const outputVideos = (state.output_files || []).filter(isDirectorVideoFilename)
      const combinedFilename = outputVideos.filter(filename => (
        filename.toLowerCase().includes('_multiclip')
      )).at(-1) || (state.seamless ? outputVideos.at(-1) : '') || ''
      const hasEveryIndividualClip = !state.seamless && clips.every(clip => (
        isDirectorVideoFilename(clip.video_filename)
      ))

      type PreparedDirectorClip = {
        asset: EditorAsset
        clip: PipelineClipState
        sourceIn: number
        duration: number
      }
      const prepared: PreparedDirectorClip[] = []
      const importedAssets: EditorAsset[] = []

      const probeVideo = async (filename: string): Promise<EditorAsset> => {
        const libraryAsset: EditorAsset = {
          id: newId('library'),
          name: pathLeaf(filename),
          type: 'video',
          origin: 'output',
          workspace: clipWorkspace,
          url: api.getFileUrl(filename, clipWorkspace),
          duration: 0,
          width: 0,
          height: 0,
          fps: 0,
          has_audio: true,
        }
        const probe = await api.probeEditorMedia(libraryAsset, currentProject.workspace)
        return {
          ...libraryAsset,
          id: newId('asset'),
          path: probe.path,
          duration: probe.duration,
          width: probe.width,
          height: probe.height,
          fps: probe.fps,
          has_audio: probe.has_audio,
          size: probe.size,
        }
      }

      if (hasEveryIndividualClip) {
        try {
          for (const clip of clips) {
            const asset = await probeVideo(clip.video_filename as string)
            importedAssets.push(asset)
            prepared.push({
              asset,
              clip,
              sourceIn: 0,
              duration: Math.max(MIN_ITEM_DURATION, asset.duration || plannedDirectorClipDuration(clip) || 5),
            })
          }
        } catch {
          // Legacy projects may retain per-shot names after their workspace
          // was renamed. Prefer the still-valid joined master below.
          prepared.length = 0
          importedAssets.length = 0
        }
      }
      if (prepared.length === 0 && combinedFilename) {
        try {
          // Seamless Director runs own one cumulative render. Reusing that
          // source with separate source-in ranges keeps every shot editable
          // without transcoding or duplicating the master file.
          const asset = await probeVideo(combinedFilename)
          importedAssets.push(asset)
          const fallbackDuration = Math.max(MIN_ITEM_DURATION, asset.duration / clips.length)
          const plannedDurations = clips.map(clip => (
            plannedDirectorClipDuration(clip) || fallbackDuration
          ))
          const plannedTotal = plannedDurations.reduce((total, duration) => total + duration, 0)
          const durationScale = asset.duration > 0 && plannedTotal > 0
            ? asset.duration / plannedTotal
            : 1
          let sourceCursor = 0
          clips.forEach((clip, index) => {
            const remaining = Math.max(0, asset.duration - sourceCursor)
            const requested = plannedDurations[index] * durationScale
            const duration = index === clips.length - 1
              ? Math.max(MIN_ITEM_DURATION, remaining || requested)
              : Math.max(MIN_ITEM_DURATION, Math.min(requested, remaining || requested))
            prepared.push({ asset, clip, sourceIn: sourceCursor, duration })
            sourceCursor += duration
          })
        } catch { /* Fall through to any surviving per-shot files. */ }
      }
      if (prepared.length === 0) {
        // A cancelled run may still have a useful completed prefix.
        for (const clip of clips) {
          if (!isDirectorVideoFilename(clip.video_filename)) continue
          try {
            const asset = await probeVideo(clip.video_filename)
            importedAssets.push(asset)
            prepared.push({
              asset,
              clip,
              sourceIn: 0,
              duration: Math.max(MIN_ITEM_DURATION, asset.duration || plannedDirectorClipDuration(clip) || 5),
            })
          } catch { /* Keep every completed partial shot that still exists. */ }
        }
      }
      if (prepared.length === 0) {
        throw new Error('This Director run has no completed video media to import yet.')
      }

      let masterAudio: EditorAsset | null = null
      let audioWarning = ''
      const audioCandidate = directorMasterAudio(state, clipWorkspace)
      if (audioCandidate) {
        try {
          const probe = await api.probeEditorMedia(audioCandidate, currentProject.workspace)
          masterAudio = {
            ...audioCandidate,
            id: newId('asset'),
            type: 'audio',
            path: probe.path,
            duration: probe.duration,
            width: 0,
            height: 0,
            fps: 0,
            has_audio: true,
            size: probe.size,
          }
          importedAssets.push(masterAudio)
        } catch {
          audioWarning = 'The Director shots were imported, but their original master soundtrack could not be found.'
        }
      } else if (state.pipeline_type === 'music_video') {
        audioWarning = 'The Director shots were imported, but this older music-video run has no saved master soundtrack.'
      }
      if (!masterAudio && state.pipeline_type === 'music_video' && combinedFilename) {
        // Older projects can lose the separately copied source song after a
        // workspace move while their final joined video remains intact. Its
        // embedded soundtrack is the exact full mix and is safe to expose as
        // an audio-only Editor asset.
        try {
          const joinedVideo = importedAssets.find(asset => (
            asset.type === 'video' && asset.name === pathLeaf(combinedFilename)
          )) || await probeVideo(combinedFilename)
          if (joinedVideo.has_audio) {
            masterAudio = {
              ...joinedVideo,
              id: newId('asset'),
              type: 'audio',
              has_audio: true,
            }
            importedAssets.push(masterAudio)
            audioWarning = ''
          }
        } catch { /* Keep the explicit missing-master warning above. */ }
      }

      const baseStart = Math.max(0, at ?? get().playhead)
      const videoTrackId = newId('video')
      const audioTrackId = masterAudio ? newId('audio') : null
      const firstItemId = newId('clip')
      let timelineCursor = baseStart
      commitProject(set, get, project => {
        importedAssets.forEach(asset => { project.assets[asset.id] = asset })
        const topVideoLayer = project.tracks
          .filter(track => track.type === 'video')
          .reduce((maximum, track) => Math.max(maximum, track.z_index), -1)
        const videoTrack: EditorTrack = {
          id: videoTrackId,
          name: `Director · ${runLabel}`.slice(0, 80),
          type: 'video',
          z_index: topVideoLayer + 1,
          muted: false,
          locked: false,
          volume: 1,
          items: [],
        }
        timelineCursor = baseStart
        prepared.forEach((entry, position) => {
          const prompt = entry.clip.window_prompts?.length
            ? entry.clip.window_prompts.join('\n\n')
            : entry.clip.video_prompt || ''
          videoTrack.items.push({
            id: position === 0 ? firstItemId : newId('clip'),
            asset_id: entry.asset.id,
            name: `Shot ${entry.clip.index + 1} · ${runLabel}`.slice(0, 140),
            start: timelineCursor,
            duration: entry.duration,
            source_in: entry.sourceIn,
            speed: 1,
            volume: 1,
            opacity: 1,
            fit: 'contain',
            transform: { x: 0, y: 0, scale: 1, rotation: 0 },
            muted: Boolean(masterAudio),
            fade_in: 0,
            fade_out: 0,
            take_asset_ids: [entry.asset.id],
            take_states: {
              [entry.asset.id]: { source_in: entry.sourceIn, speed: 1 },
            },
            director: {
              pipeline_id: state.pipeline_id,
              clip_index: entry.clip.index,
              pipeline_type: state.pipeline_type,
              workspace: clipWorkspace,
              video_prompt: prompt,
              window_prompts: entry.clip.window_prompts?.length
                ? [...entry.clip.window_prompts]
                : undefined,
            },
          })
          timelineCursor += entry.duration
        })
        project.tracks.push(videoTrack)

        if (masterAudio && audioTrackId) {
          project.tracks.push({
            id: audioTrackId,
            name: `Director music · ${runLabel}`.slice(0, 80),
            type: 'audio',
            z_index: 0,
            muted: false,
            locked: false,
            volume: 1,
            items: [{
              id: newId('audio-clip'),
              asset_id: masterAudio.id,
              name: masterAudio.name,
              start: baseStart,
              duration: Math.max(MIN_ITEM_DURATION, masterAudio.duration),
              source_in: 0,
              speed: 1,
              volume: 1,
              opacity: 1,
              fit: 'contain',
              transform: { x: 0, y: 0, scale: 1, rotation: 0 },
              fade_in: 0,
              fade_out: 0,
            }],
          })
        }
      })
      set(state => ({
        selectedItemId: firstItemId,
        selectedItemIds: [firstItemId],
        selectedTrackId: videoTrackId,
        playhead: baseStart,
        mobilePanel: 'timeline',
        library: [
          ...importedAssets,
          ...state.library.filter(asset => !importedAssets.some(imported => (
            imported.name === asset.name && imported.workspace === asset.workspace
          ))),
        ],
        error: audioWarning || (
          prepared.length < clips.length
            ? `Imported ${prepared.length} of ${clips.length} completed Director shots.`
            : null
        ),
      }))
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Director run could not be imported.' })
    } finally {
      set({ directorImportingId: null })
    }
  },

  setDirectorDraftPrompt: (itemId, prompt) => {
    set(state => {
      const current = state.project
      const located = current ? itemLocation(current, itemId) : null
      if (!current || !located?.item.director || located.item.director.draft_video_prompt === prompt) return {}
      const next = cloneProject(current)
      const target = itemLocation(next, itemId)
      if (!target?.item.director) return {}
      target.item.director = { ...target.item.director, draft_video_prompt: prompt }
      next.updated_at = Date.now() / 1000
      return { project: next, dirty: true }
    })
  },

  clearDirectorRerunError: (itemId) => {
    set(state => {
      if (!state.directorRerunErrors[itemId]) return {}
      const directorRerunErrors = { ...state.directorRerunErrors }
      delete directorRerunErrors[itemId]
      return { directorRerunErrors }
    })
  },

  rerunDirectorClip: async (itemId, prompt) => {
    if (get().directorRerunItemId) return
    const project = get().project
    const located = project ? itemLocation(project, itemId) : null
    const provenance = located?.item.director
    if (!project || !located || located.track.type !== 'video' || !provenance) {
      set({ error: 'Select a Director shot in the timeline before rerunning it.' })
      return
    }
    const requestedPrompt = prompt ?? provenance.draft_video_prompt ?? (
      provenance.window_prompts?.length
        ? provenance.window_prompts.join('\n\n')
        : provenance.video_prompt || ''
    )
    set(state => {
      const directorRerunErrors = { ...state.directorRerunErrors }
      delete directorRerunErrors[itemId]
      return { directorRerunErrors, error: null, playing: false }
    })
    get().setDirectorDraftPrompt(itemId, requestedPrompt)
    if (!requestedPrompt.trim()) {
      set(state => ({
        directorRerunErrors: {
          ...state.directorRerunErrors,
          [itemId]: { projectId: project.id, message: 'Enter a video prompt before rerunning this shot.' },
        },
        error: null,
      }))
      return
    }
    set({ directorRerunItemId: itemId, error: null, playing: false })
    try {
      const saved = await get().saveProject()
      if (!saved) {
        throw new Error(get().error || 'Unable to save the Director prompt draft before rerunning the shot.')
      }
      const result = await api.rerunClipVideo(
        provenance.pipeline_id,
        provenance.clip_index,
        requestedPrompt,
      )
      const outputName = pathLeaf(result.filename)
      const outputResponse = await api.fetchOutputs(0, 0, { workspace: provenance.workspace })
      const output = outputResponse.outputs.find(candidate => (
        candidate.name === outputName || candidate.name === result.filename
      ))
      const libraryAsset: EditorAsset = output
        ? libraryAssetFromOutput(output, 'output', provenance.workspace)
        : {
            id: newId('library'),
            name: outputName,
            type: 'video',
            origin: 'output',
            workspace: provenance.workspace,
            path: result.filename,
            url: api.getFileUrl(outputName, provenance.workspace),
            duration: 0,
            width: 0,
            height: 0,
            fps: 0,
            has_audio: true,
          }
      const probe = await api.probeEditorMedia(libraryAsset, saved.workspace)
      const generatedAsset: EditorAsset = {
        ...libraryAsset,
        id: newId('asset'),
        type: 'video',
        path: probe.path,
        duration: probe.duration,
        width: probe.width,
        height: probe.height,
        fps: probe.fps,
        has_audio: probe.has_audio,
        size: probe.size,
      }
      const active = get().project
      const sourceProject = active?.id === saved.id
        ? active
        : await api.fetchEditorProject(saved.id, saved.workspace)
      const before = cloneProject(sourceProject)
      const next = cloneProject(sourceProject)
      const target = itemLocation(next, itemId)
      if (!target?.item.director) throw new Error('The originating Director shot no longer exists.')
      next.assets[generatedAsset.id] = generatedAsset
      const originalAssetId = target.item.asset_id || ''
      target.item.take_asset_ids = uniqueItemIds([
        ...(target.item.take_asset_ids || []),
        originalAssetId,
        generatedAsset.id,
      ]).filter(id => Boolean(next.assets[id]))
      target.item.take_states = {
        ...(target.item.take_states || {}),
        ...(originalAssetId ? {
          [originalAssetId]: {
            source_in: target.item.source_in,
            speed: target.item.speed,
          },
        } : {}),
        [generatedAsset.id]: { source_in: 0, speed: 1 },
      }
      target.item.ai_history = [
        ...(target.item.ai_history || []),
        {
          id: newId('ai-result'),
          tool: 'director_rerun' as const,
          asset_id: generatedAsset.id,
          created_at: Date.now() / 1000,
        },
      ].slice(-100)
      target.item.asset_id = generatedAsset.id
      target.item.name = `Shot ${provenance.clip_index + 1} · rerun`
      target.item.source_in = 0
      target.item.speed = 1
      target.item.director = {
        ...target.item.director,
        video_prompt: requestedPrompt,
        window_prompts: undefined,
      }
      clampItemToSource(next, target.item)
      next.updated_at = Date.now() / 1000
      const persisted = await api.saveEditorProject(next)
      set(state => {
        let projectUpdate: Partial<EditorState> = {}
        if (state.project?.id === persisted.id) {
          let project = persisted
          let dirty = false
          const draftBaseline = new Map<string, string | undefined>()
          next.tracks.forEach(track => track.items.forEach(item => {
            if (item.director) draftBaseline.set(item.id, item.director.draft_video_prompt)
          }))
          state.project.tracks.forEach(track => track.items.forEach(item => {
            if (!item.director || item.director.draft_video_prompt === draftBaseline.get(item.id)) return
            const persistedTarget = itemLocation(project, item.id)
            if (!persistedTarget?.item.director) return
            if (project === persisted) project = cloneProject(persisted)
            const mergedTarget = itemLocation(project, item.id)
            if (!mergedTarget?.item.director) return
            const director = { ...mergedTarget.item.director }
            if (item.director.draft_video_prompt === undefined) delete director.draft_video_prompt
            else director.draft_video_prompt = item.director.draft_video_prompt
            mergedTarget.item.director = director
            project.updated_at = Date.now() / 1000
            dirty = true
          }))
          projectUpdate = {
            project,
            dirty,
            history: [...state.history, before].slice(-HISTORY_LIMIT),
            future: [],
          }
        }
        return {
          ...projectUpdate,
          library: [generatedAsset, ...state.library.filter(asset => (
            asset.name !== generatedAsset.name || asset.workspace !== generatedAsset.workspace
          ))],
          error: null,
        }
      })
      await get().refreshProjects()
      void useStore.getState().loadOutputs()
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Director shot rerun failed.'
      set(state => ({
        directorRerunErrors: {
          ...state.directorRerunErrors,
          [itemId]: { projectId: project.id, message },
        },
        error: null,
      }))
    } finally {
      set({ directorRerunItemId: null })
    }
  },

  addTitle: (at, preferredTrackId) => {
    const itemId = newId('title')
    const requestedStart = Math.max(0, at ?? get().playhead)
    let placedStart = requestedStart
    commitProject(set, get, project => {
      const track = bestTrack(project, 'text', preferredTrackId)
      placedStart = closestAvailableEditorStart(track, requestedStart, 3, undefined, true)
      track.items.push({
        id: itemId,
        name: 'Title',
        start: placedStart,
        duration: 3,
        source_in: 0,
        speed: 1,
        volume: 1,
        opacity: 1,
        fit: 'contain',
        transform: { x: 0, y: 0, scale: 1, rotation: 0 },
        fade_in: 0,
        fade_out: 0,
        text: 'Your title',
        style: {
          x: 0,
          y: 0,
          font_family: DEFAULT_EDITOR_FONT,
          font_size: 64,
          color: '#ffffff',
          background_color: '#000000',
          background_opacity: 0.32,
          text_align: 'center',
        },
      })
      track.items.sort((left, right) => left.start - right.start)
    })
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === itemId))
    set({
      selectedItemId: itemId,
      selectedItemIds: [itemId],
      selectedTrackId: track?.id || null,
      playhead: placedStart,
      mobilePanel: 'inspector',
    })
  },

  addGraphicOverlay: (layout = 'lower-third', at, preferredTrackId) => {
    const itemId = newId('graphic')
    const layoutNames: Record<EditorGraphicLayout, string> = {
      'lower-third': 'Lower third',
      'feature-panel': 'Feature panel',
      'full-title': 'Full title',
    }
    const requestedStart = Math.max(0, at ?? get().playhead)
    let placedStart = requestedStart
    commitProject(set, get, project => {
      const track = bestTrack(project, 'text', preferredTrackId)
      placedStart = closestAvailableEditorStart(track, requestedStart, 4, undefined, true)
      track.items.push({
        id: itemId,
        name: `Graphic overlay · ${layoutNames[layout]}`,
        start: placedStart,
        duration: 4,
        source_in: 0,
        speed: 1,
        volume: 1,
        opacity: 1,
        fit: 'contain',
        transform: { x: 0, y: 0, scale: 1, rotation: 0 },
        fade_in: 0,
        fade_out: 0,
        graphic: createEditorGraphic(layout, () => newId('graphic-el')),
      })
      track.items.sort((left, right) => left.start - right.start)
    })
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === itemId))
    set({
      selectedItemId: itemId,
      selectedItemIds: [itemId],
      selectedTrackId: track?.id || null,
      playhead: placedStart,
      mobilePanel: 'inspector',
    })
  },

  addAnimatedTitle: (asset, options) => {
    const current = get().project
    if (!current || current.id !== options.projectId || current.workspace !== options.workspace) return false
    const existing = current.tracks.some(track => track.items.some(item => item.animated_title_id === options.id))
    if (existing) return true
    let placed: { itemId: string; trackId: string; start: number } | undefined
    commitProject(set, get, project => {
      placed = insertAnimatedTitle(project, asset, { ...options, itemId: newId('title-fx'), trackId: newId('title-fx-track') })
    })
    if (!placed) return false
    set({ selectedItemId: placed.itemId, selectedItemIds: [placed.itemId], selectedTrackId: placed.trackId,
      playhead: placed.start, playing: false, mobilePanel: 'inspector' })
    return true
  },

  addTrack: type => {
    const trackId = newId(type)
    commitProject(set, get, project => {
      const count = project.tracks.filter(track => track.type === type).length + 1
      const topLayer = project.tracks
        .filter(track => track.type === type)
        .reduce(
          (maximum, track) => Math.max(maximum, track.z_index),
          type === 'text' ? 9 : -1,
        )
      project.tracks.push({
        id: trackId,
        name: `${type === 'video' ? 'Video' : type === 'audio' ? 'Audio' : 'Titles'} ${count}`,
        type,
        z_index: topLayer + 1,
        muted: false,
        locked: false,
        volume: 1,
        items: [],
      })
    })
    set({ selectedItemId: null, selectedItemIds: [], selectedTrackId: trackId, mobilePanel: 'inspector' })
  },
  renameTrack: (trackId, name) => commitProject(set, get, project => {
    const track = project.tracks.find(candidate => candidate.id === trackId)
    if (track) track.name = name.trimStart().slice(0, 80) || track.type
  }),
  setTrackVolume: (trackId, volume) => commitProject(set, get, project => {
    const track = project.tracks.find(candidate => candidate.id === trackId)
    if (track) track.volume = Math.max(0, Math.min(4, volume))
  }),
  setTrackZIndex: (trackId, zIndex) => commitProject(set, get, project => {
    const track = project.tracks.find(candidate => candidate.id === trackId)
    if (track) track.z_index = Math.max(-100, Math.min(100, Math.round(zIndex)))
  }),
  toggleTrackMute: trackId => commitProject(set, get, project => {
    const track = project.tracks.find(candidate => candidate.id === trackId)
    if (track) track.muted = !track.muted
  }),
  toggleTrackLock: trackId => commitProject(set, get, project => {
    const track = project.tracks.find(candidate => candidate.id === trackId)
    if (track) track.locked = !track.locked
  }),
  removeTrack: trackId => {
    commitProject(set, get, project => {
      const index = project.tracks.findIndex(track => track.id === trackId)
      if (index < 0) return
      project.tracks.splice(index, 1)
    })
    if (!get().project?.tracks.some(track => track.id === trackId)) {
      set({ selectedItemId: null, selectedItemIds: [], selectedTrackId: null })
    }
  },

  selectItem: (itemId, trackId = null, additive = false) => set(state => {
    if (!itemId) {
      return {
        selectedItemId: null,
        selectedItemIds: [],
        selectedTrackId: trackId,
        ...(trackId ? { mobilePanel: 'inspector' as const } : {}),
      }
    }
    const linkedIds = state.project ? linkedEditorItemIds(state.project, [itemId]) : [itemId]
    const selectedItemIds = additive
      ? linkedIds.every(id => state.selectedItemIds.includes(id))
        ? state.selectedItemIds.filter(id => !linkedIds.includes(id))
        : uniqueItemIds([...state.selectedItemIds, ...linkedIds])
      : linkedIds
    const primary = selectedItemIds.includes(itemId)
      ? itemId
      : selectedItemIds.at(-1) || null
    return {
      selectedItemId: primary,
      selectedItemIds,
      selectedTrackId: trackId,
      mobilePanel: 'inspector' as const,
    }
  }),
  selectItems: (itemIds, primaryItemId = null, trackId = null) => set(state => {
    const selectedItemIds = state.project
      ? linkedEditorItemIds(state.project, itemIds)
      : uniqueItemIds(itemIds)
    const selectedItemId = primaryItemId && selectedItemIds.includes(primaryItemId)
      ? primaryItemId
      : selectedItemIds.at(-1) || null
    const primaryTrack = selectedItemId && state.project
      ? itemLocation(state.project, selectedItemId)?.track.id || trackId
      : trackId
    return {
      selectedItemId,
      selectedItemIds,
      selectedTrackId: primaryTrack,
      ...(selectedItemId || primaryTrack ? { mobilePanel: 'inspector' as const } : {}),
    }
  }),
  setPlayhead: seconds => set({ playhead: Math.max(0, seconds) }),
  setPlaying: playing => set({ playing }),
  setPixelsPerSecond: value => set({ pixelsPerSecond: Math.max(20, Math.min(180, value)) }),
  setSnapping: snapping => set({ snapping }),
  setRipple: ripple => set({ ripple }),
  setMobilePanel: mobilePanel => set({ mobilePanel }),
  setAIWorkspaceOpen: aiWorkspaceOpen => set({ aiWorkspaceOpen }),
  addMarker: time => commitProject(set, get, project => {
    const marker: EditorMarker = {
      id: newId('marker'),
      time: Math.max(0, time ?? get().playhead),
      label: `Marker ${(project.markers?.length || 0) + 1}`,
      color: '#f59e0b',
    }
    project.markers = [...(project.markers || []), marker]
      .sort((left, right) => left.time - right.time)
  }),
  updateMarker: (markerId, patch) => commitProject(set, get, project => {
    const marker = (project.markers || []).find(candidate => candidate.id === markerId)
    if (!marker) return
    Object.assign(marker, patch)
    marker.time = Math.max(0, Number.isFinite(marker.time) ? marker.time : 0)
    marker.label = marker.label.trim().slice(0, 120) || 'Marker'
    if (!/^#[0-9a-f]{6}$/i.test(marker.color)) marker.color = '#f59e0b'
    project.markers.sort((left, right) => left.time - right.time)
  }),
  removeMarker: markerId => commitProject(set, get, project => {
    project.markers = (project.markers || []).filter(marker => marker.id !== markerId)
  }),
  applyAutoEditProposal: (proposal, actionIds) => {
    const current = get().project
    if (!current) return false
    try {
      if (current.auto_edit_history?.some(entry => entry.proposal_id === proposal.proposal_id)) {
        throw new Error('This proposal was already applied. Undo it or request a revised plan.')
      }
      const { project: next } = previewEditorAutoEdit(current, proposal, actionIds)
      next.updated_at = Date.now() / 1000
      next.auto_edit_history = [...(current.auto_edit_history || []), {
        proposal_id: proposal.proposal_id, action_ids: [...actionIds],
        base_revision: proposal.base_revision, applied_at: next.updated_at, summary: proposal.summary,
      }].slice(-20)
      set(state => ({ project: next, dirty: true, playing: false,
        history: [...state.history, current].slice(-HISTORY_LIMIT), future: [], error: null }))
      return true
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'This automatic edit could not be applied.' })
      return false
    }
  },
  executeEditOperations: operations => {
    if (!get().project || operations.length === 0) return false
    try {
      commitProject(set, get, project => operations.forEach(operation => applyEditorEditOperation(project, operation)))
      return true
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'This edit could not be applied.' })
      return false
    }
  },
  updateItem: (itemId, patch) => {
    try {
      commitProject(set, get, project => {
        const located = itemLocation(project, itemId)
        if (!located || located.track.locked) return
        const originalEnd = located.item.start + located.item.duration
        const changesStart = Object.prototype.hasOwnProperty.call(patch, 'start')
        const changesDuration = Object.prototype.hasOwnProperty.call(patch, 'duration')
        const changesStructure = changesStart || changesDuration
        const changesIncomingTransition = (
          Object.prototype.hasOwnProperty.call(patch, 'fade_in')
          || Object.prototype.hasOwnProperty.call(patch, 'transition_in')
        )
        const changesOutgoingTransition = (
          Object.prototype.hasOwnProperty.call(patch, 'fade_out')
          || Object.prototype.hasOwnProperty.call(patch, 'transition_out')
        )
        const orderedBeforeEdit = [...located.track.items].sort((left, right) => left.start - right.start)
        const originalIndex = orderedBeforeEdit.findIndex(item => item.id === itemId)
        const outgoingOverlap = orderedBeforeEdit[originalIndex + 1]
        const hasIncomingOverlap = (located.item.transition_overlap || 0) > 0
        const hasOutgoingOverlap = (outgoingOverlap?.transition_overlap || 0) > 0

        // Timeline moves and trims invalidate overlap geometry. Clear both
        // sides through the canonical operation so following clips return to
        // a butt cut before the manual edit is applied.
        if (changesStructure) {
          if (hasIncomingOverlap) {
            applyEditorEditOperation(project, { type: 'crossfade', itemId, seconds: 0 })
          }
          if (hasOutgoingOverlap && outgoingOverlap) {
            applyEditorEditOperation(project, { type: 'crossfade', itemId: outgoingOverlap.id, seconds: 0 })
          }
        } else {
          if (hasIncomingOverlap && changesIncomingTransition) {
            const requestedTransition = Object.prototype.hasOwnProperty.call(patch, 'transition_in')
              ? patch.transition_in
              : located.item.transition_in || 'dissolve'
            const requestedFade = Object.prototype.hasOwnProperty.call(patch, 'fade_in')
              ? Number(patch.fade_in)
              : Number(located.item.fade_in || 0)
            if (requestedTransition !== 'dissolve' || !Number.isFinite(requestedFade) || requestedFade <= 0) {
              applyEditorEditOperation(project, { type: 'crossfade', itemId, seconds: 0 })
              if (requestedTransition === 'dissolve') {
                patch = { ...patch, transition_in: 'none', fade_in: 0 }
              }
            } else {
              const previous = orderedBeforeEdit[originalIndex - 1]
              if (!previous) {
                located.item.transition_overlap = 0
                located.item.transition_in = 'none'
                located.item.fade_in = 0
              } else {
                const overlap = Math.max(0, Math.min(
                  requestedFade,
                  previous.duration,
                  located.item.duration,
                ))
                applyEditorEditOperation(project, { type: 'crossfade', itemId, seconds: overlap })
                patch = { ...patch, transition_in: 'dissolve', fade_in: overlap }
              }
            }
          }
          if (hasOutgoingOverlap && outgoingOverlap && changesOutgoingTransition) {
            applyEditorEditOperation(project, { type: 'crossfade', itemId: outgoingOverlap.id, seconds: 0 })
          }
        }

        const originalEndAfterTransitions = located.item.start + located.item.duration
        Object.assign(located.item, patch)
        located.item.start = Math.max(0, Number.isFinite(located.item.start) ? located.item.start : 0)
        located.item.duration = Math.max(
          MIN_ITEM_DURATION,
          Number.isFinite(located.item.duration) ? located.item.duration : MIN_ITEM_DURATION,
        )
        clampItemToSource(project, located.item)
        if (changesStart) {
          located.item.start = closestAvailableEditorStart(
            located.track,
            located.item.start,
            located.item.duration,
            located.item.id,
          )
        } else if (changesDuration) {
          const nextStart = nextEditorItemStart(located.track, located.item.id, originalEndAfterTransitions || originalEnd)
          if (nextStart !== null) {
            located.item.duration = Math.max(
              MIN_ITEM_DURATION,
              Math.min(located.item.duration, nextStart - located.item.start),
            )
          }
        }
        located.item.fade_in = Math.max(0, Math.min(located.item.duration, located.item.fade_in || 0))
        located.item.fade_out = Math.max(0, Math.min(located.item.duration, located.item.fade_out || 0))
        if (changesStart) located.track.items.sort((left, right) => left.start - right.start)
      })
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'This clip edit could not be applied.' })
    }
  },
  moveItem: (itemId, start, trackId) => {
    const current = get().project
    if (!current) return
    const selectedSeeds = get().selectedItemIds.includes(itemId)
      ? get().selectedItemIds
      : [itemId]
    const affectedIds = linkedEditorItemIds(current, selectedSeeds)
    commitProject(set, get, project => {
      const located = itemLocation(project, itemId)
      if (!located || located.track.locked) return
      const multiMove = affectedIds.length > 1
      const destination = !multiMove && trackId
        ? project.tracks.find(track => (
            track.id === trackId
            && track.type === located.track.type
            && !track.locked
          ))
        : located.track
      if (!destination) return

      const nextPrimaryStart = closestAvailableEditorStart(
        destination,
        start,
        located.item.duration,
        located.item.id,
      )
      if (multiMove) {
        let delta = nextPrimaryStart - located.item.start
        const selectedLocations = affectedIds
          .map(id => itemLocation(project, id))
          .filter((entry): entry is NonNullable<ReturnType<typeof itemLocation>> => Boolean(entry))
        const earliest = Math.min(...selectedLocations.map(entry => entry.item.start))
        if (earliest + delta < 0) delta = -earliest
        const moving = new Set(selectedLocations.map(entry => entry.item.id))
        const canMove = selectedLocations.every(entry => {
          const proposedStart = entry.item.start + delta
          const proposedEnd = proposedStart + entry.item.duration
          return !entry.track.items.some(other => (
            !moving.has(other.id)
            && proposedStart < other.start + other.duration - 1e-6
            && proposedEnd > other.start + 1e-6
          ))
        })
        if (!canMove) return
        selectedLocations.forEach(entry => { entry.item.start = Math.max(0, entry.item.start + delta) })
        project.tracks.forEach(track => track.items.sort((left, right) => left.start - right.start))
        return
      }
      located.item.start = nextPrimaryStart
      if (destination.id !== located.track.id) {
        located.track.items.splice(located.itemIndex, 1)
        destination.items.push(located.item)
      }
      located.track.items.sort((a, b) => a.start - b.start)
      if (destination.id !== located.track.id) {
        destination.items.sort((a, b) => a.start - b.start)
      }
    })
    const destination = get().project?.tracks.find(track => track.items.some(item => item.id === itemId))
    if (destination) set({ selectedTrackId: destination.id })
  },
  trimItem: (itemId, edge, time) => commitProject(set, get, project => {
    const located = itemLocation(project, itemId)
    if (!located || located.track.locked) return
    const { item } = located
    const originalStart = item.start
    const originalEnd = item.start + item.duration
    const affectedIds = linkedEditorItemIds(project, [itemId])
    if (affectedIds.length > 1) {
      const linked = affectedIds
        .map(id => itemLocation(project, id))
        .filter((entry): entry is NonNullable<ReturnType<typeof itemLocation>> => Boolean(entry))
      if (linked.some(entry => entry.track.locked)) return
      if (edge === 'start') {
        const previousEnd = previousEditorItemEnd(located.track, item.id, originalStart)
        const requestedStart = Math.max(
          previousEnd,
          Math.min(originalEnd - MIN_ITEM_DURATION, time),
        )
        const delta = requestedStart - originalStart
        const valid = linked.every(entry => {
          const proposedStart = entry.item.start + delta
          const proposedDuration = entry.item.duration - delta
          return proposedStart >= previousEditorItemEnd(entry.track, entry.item.id, entry.item.start) - 1e-6
            && proposedDuration >= MIN_ITEM_DURATION
        })
        if (!valid) return
        linked.forEach(entry => {
          entry.item.start += delta
          entry.item.duration -= delta
          entry.item.source_in = Math.max(0, entry.item.source_in + delta * entry.item.speed)
          entry.item.fade_in = Math.min(entry.item.duration, entry.item.fade_in || 0)
          entry.item.fade_out = Math.min(entry.item.duration, entry.item.fade_out || 0)
          clampItemToSource(project, entry.item)
        })
      } else {
        const requestedEnd = Math.max(originalStart + MIN_ITEM_DURATION, time)
        const delta = requestedEnd - originalEnd
        const valid = linked.every(entry => {
          const proposedEnd = entry.item.start + entry.item.duration + delta
          const nextStart = nextEditorItemStart(
            entry.track,
            entry.item.id,
            entry.item.start + entry.item.duration,
          )
          return entry.item.duration + delta >= MIN_ITEM_DURATION
            && (nextStart === null || proposedEnd <= nextStart + 1e-6)
        })
        if (!valid) return
        linked.forEach(entry => {
          entry.item.duration = Math.max(MIN_ITEM_DURATION, entry.item.duration + delta)
          entry.item.fade_in = Math.min(entry.item.duration, entry.item.fade_in || 0)
          entry.item.fade_out = Math.min(entry.item.duration, entry.item.fade_out || 0)
          clampItemToSource(project, entry.item)
        })
      }
      return
    }
    if (edge === 'start') {
      const previousEnd = previousEditorItemEnd(located.track, item.id, originalStart)
      const nextStart = Math.max(
        previousEnd,
        Math.min(originalEnd - MIN_ITEM_DURATION, time),
      )
      const delta = nextStart - originalStart
      item.start = nextStart
      item.duration = originalEnd - nextStart
      item.source_in = Math.max(0, item.source_in + delta * item.speed)
    } else {
      const nextStart = nextEditorItemStart(located.track, item.id, originalEnd)
      const requestedEnd = Math.max(item.start + MIN_ITEM_DURATION, time)
      const end = nextStart === null ? requestedEnd : Math.min(requestedEnd, nextStart)
      item.duration = Math.max(MIN_ITEM_DURATION, end - item.start)
    }
    item.fade_in = Math.min(item.duration, item.fade_in || 0)
    item.fade_out = Math.min(item.duration, item.fade_out || 0)
    clampItemToSource(project, item)
  }),
  splitSelected: () => {
    const selected = get().selectedItemId
    const playhead = get().playhead
    if (!selected) return
    const current = get().project
    if (!current) return
    const targets = selectedEditorItemIds(get())
      .filter(id => {
        const located = itemLocation(current, id)
        return Boolean(located && playhead > located.item.start + MIN_ITEM_DURATION
          && playhead < located.item.start + located.item.duration - MIN_ITEM_DURATION)
      })
    if (targets.length === 0) return
    const newIds = new Map(targets.map(id => [id, newId('clip')]))
    const newLinkGroups = new Map<string, string>()
    commitProject(set, get, project => {
      targets.forEach(targetId => {
        const located = itemLocation(project, targetId)
        if (!located || located.track.locked) return
        const { item, track, itemIndex } = located
        const splitOffset = playhead - item.start
        if (splitOffset <= MIN_ITEM_DURATION || splitOffset >= item.duration - MIN_ITEM_DURATION) return
        const rightLinkGroup = item.link_group_id
          ? newLinkGroups.get(item.link_group_id) || newId('link')
          : undefined
        if (item.link_group_id && rightLinkGroup) newLinkGroups.set(item.link_group_id, rightLinkGroup)
        const right = cloneTimelineItem(item, {
          id: newIds.get(targetId) || newId('clip'),
          start: playhead,
          duration: item.duration - splitOffset,
          source_in: item.source_in + splitOffset * item.speed,
          link_group_id: rightLinkGroup,
          fade_in: 0,
          transition_in: 'none',
        })
        item.duration = splitOffset
        item.fade_out = 0
        item.transition_out = 'none'
        item.fade_in = Math.min(item.duration, item.fade_in || 0)
        right.fade_out = Math.min(right.duration, right.fade_out || 0)
        track.items.splice(itemIndex + 1, 0, right)
      })
    })
    const primaryRightId = newIds.get(selected) || newIds.values().next().value
    const rightIds = Array.from(newIds.values())
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === primaryRightId))
    if (track && primaryRightId) set({ selectedItemId: primaryRightId, selectedItemIds: rightIds, selectedTrackId: track.id })
  },
  duplicateSelected: () => {
    const selected = get().selectedItemId
    const current = get().project
    if (!selected || !current) return
    const targets = selectedEditorItemIds(get())
    if (targets.length === 0) return
    const duplicateIds = new Map(targets.map(id => [id, newId('clip')]))
    commitProject(set, get, project => {
      const locations = targets
        .map(id => itemLocation(project, id))
        .filter((entry): entry is NonNullable<ReturnType<typeof itemLocation>> => Boolean(entry && !entry.track.locked))
      if (locations.length === 0) return
      const moving = new Set(locations.map(entry => entry.item.id))
      const minimumStart = Math.min(...locations.map(entry => entry.item.start))
      const maximumEnd = Math.max(...locations.map(entry => entry.item.start + entry.item.duration))
      let delta = maximumEnd - minimumStart
      for (let attempt = 0; attempt < 100; attempt += 1) {
        let requiredShift = 0
        locations.forEach(entry => {
          const proposedStart = entry.item.start + delta
          const proposedEnd = proposedStart + entry.item.duration
          entry.track.items.forEach(other => {
            if (moving.has(other.id)) return
            if (proposedStart < other.start + other.duration - 1e-6 && proposedEnd > other.start + 1e-6) {
              requiredShift = Math.max(requiredShift, other.start + other.duration - proposedStart)
            }
          })
        })
        if (requiredShift <= 1e-6) break
        delta += requiredShift
      }
      const groupIds = new Map<string, string>()
      locations.forEach(entry => {
        const nextGroup = entry.item.link_group_id
          ? groupIds.get(entry.item.link_group_id) || newId('link')
          : undefined
        if (entry.item.link_group_id && nextGroup) groupIds.set(entry.item.link_group_id, nextGroup)
        entry.track.items.push(cloneTimelineItem(entry.item, {
          id: duplicateIds.get(entry.item.id) || newId('clip'),
          start: entry.item.start + delta,
          link_group_id: nextGroup,
        }))
      })
      project.tracks.forEach(track => track.items.sort((left, right) => left.start - right.start))
    })
    const primaryId = duplicateIds.get(selected) || duplicateIds.values().next().value
    const ids = Array.from(duplicateIds.values())
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === primaryId))
    if (track && primaryId) set({ selectedItemId: primaryId, selectedItemIds: ids, selectedTrackId: track.id })
  },
  copySelected: () => {
    const project = get().project
    if (!project) return
    const targets = selectedEditorItemIds(get())
    const entries = targets.flatMap(itemId => {
      const located = itemLocation(project, itemId)
      if (!located) return []
      const asset = located.item.asset_id ? project.assets[located.item.asset_id] : undefined
      return [{
        item: cloneTimelineItem(located.item),
        trackType: located.track.type,
        trackId: located.track.id,
        asset: asset ? { ...asset } : undefined,
      }]
    })
    if (entries.length === 0) return
    set({
      clipboard: {
        entries,
        anchorStart: Math.min(...entries.map(entry => entry.item.start)),
      },
    })
  },
  cutSelected: () => {
    get().copySelected()
    if (get().clipboard) get().deleteSelected()
  },
  pasteClipboard: () => {
    const clipboard = get().clipboard
    const project = get().project
    if (!clipboard || !project) return
    const start = Math.max(0, get().playhead)
    const newIds = clipboard.entries.map(entry => ({ entry, id: newId(entry.trackType === 'text' ? 'title' : 'clip') }))
    const preferredTrackId = get().selectedTrackId || undefined
    commitProject(set, get, next => {
      const trackMap = new Map<string, EditorTrack>()
      const groupMap = new Map<string, string>()
      let offset = start - clipboard.anchorStart
      const minimumProposed = Math.min(...clipboard.entries.map(entry => entry.item.start + offset))
      if (minimumProposed < 0) offset -= minimumProposed
      newIds.forEach(({ entry }) => {
        if (entry.asset) next.assets[entry.asset.id] = { ...entry.asset }
        if (!trackMap.has(entry.trackId)) {
          const exact = next.tracks.find(track => track.id === entry.trackId && track.type === entry.trackType && !track.locked)
          trackMap.set(entry.trackId, exact || bestTrack(next, entry.trackType, preferredTrackId))
        }
      })
      // Keep a pasted group together. If any lane is occupied, advance the
      // whole group until every clip can be placed without overlap.
      for (let attempt = 0; attempt < 100; attempt += 1) {
        let requiredShift = 0
        newIds.forEach(({ entry }) => {
          const track = trackMap.get(entry.trackId)
          if (!track) return
          const proposedStart = entry.item.start + offset
          const proposedEnd = proposedStart + entry.item.duration
          track.items.forEach(other => {
            if (proposedStart < other.start + other.duration - 1e-6 && proposedEnd > other.start + 1e-6) {
              requiredShift = Math.max(requiredShift, other.start + other.duration - proposedStart)
            }
          })
        })
        if (requiredShift <= 1e-6) break
        offset += requiredShift
      }
      newIds.forEach(({ entry, id }) => {
        const track = trackMap.get(entry.trackId)
        if (!track) return
        const nextGroup = entry.item.link_group_id
          ? groupMap.get(entry.item.link_group_id) || newId('link')
          : undefined
        if (entry.item.link_group_id && nextGroup) groupMap.set(entry.item.link_group_id, nextGroup)
        track.items.push(cloneTimelineItem(entry.item, {
          id,
          start: entry.item.start + offset,
          link_group_id: nextGroup,
        }))
      })
      next.tracks.forEach(track => track.items.sort((left, right) => left.start - right.start))
    })
    const itemIds = newIds.map(entry => entry.id)
    const primaryId = itemIds[0]
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === primaryId))
    const primary = track?.items.find(item => item.id === primaryId)
    if (track && primary) set({ selectedItemId: primaryId, selectedItemIds: itemIds, selectedTrackId: track.id, playhead: primary.start })
  },
  detachSelectedAudio: () => {
    const selected = get().selectedItemId
    const current = get().project
    if (!selected || !current) return
    const located = itemLocation(current, selected)
    const asset = located?.item.asset_id ? current.assets[located.item.asset_id] : undefined
    if (!located || located.track.type !== 'video' || !asset?.has_audio || located.item.muted) return
    const audioItemId = newId('audio')
    const linkGroupId = located.item.link_group_id || newId('link')
    commitProject(set, get, project => {
      const source = itemLocation(project, selected)
      if (!source || source.track.locked) return
      let audioTrack = project.tracks.find(track => (
        track.type === 'audio'
        && !track.locked
        && canPlaceEditorItem(track, source.item.start, source.item.duration)
      ))
      if (!audioTrack) {
        const audioTracks = project.tracks.filter(track => track.type === 'audio')
        const topLayer = audioTracks.reduce(
          (maximum, track) => Math.max(maximum, track.z_index),
          -1,
        )
        audioTrack = {
          id: newId('audio'),
          name: `Audio ${audioTracks.length + 1}`,
          type: 'audio',
          z_index: topLayer + 1,
          muted: false,
          locked: false,
          volume: 1,
          items: [],
        }
        project.tracks.push(audioTrack)
      }
      source.item.muted = true
      source.item.link_group_id = linkGroupId
      audioTrack.items.push(cloneTimelineItem(source.item, {
        id: audioItemId,
        name: `${source.item.name} · audio`,
        muted: false,
        link_group_id: linkGroupId,
        opacity: 1,
        style: undefined,
        keying: undefined,
        color: undefined,
        keyframes: source.item.keyframes?.volume
          ? { volume: source.item.keyframes.volume.map(frame => ({ ...frame })) }
          : undefined,
      }))
      audioTrack.items.sort((a, b) => a.start - b.start)
    })
    const track = get().project?.tracks.find(candidate => candidate.items.some(item => item.id === audioItemId))
    if (track) set({ selectedItemId: audioItemId, selectedItemIds: [selected, audioItemId], selectedTrackId: track.id })
  },
  linkSelected: () => {
    const current = get().project
    const selected = get().selectedItemIds
    if (!current || selected.length < 2) return
    const groupId = newId('link')
    commitProject(set, get, project => {
      selected.forEach(itemId => {
        const located = itemLocation(project, itemId)
        if (located && !located.track.locked) located.item.link_group_id = groupId
      })
    })
  },
  unlinkSelected: () => {
    const current = get().project
    if (!current) return
    const selected = selectedEditorItemIds(get())
    if (selected.length === 0) return
    commitProject(set, get, project => {
      selected.forEach(itemId => {
        const located = itemLocation(project, itemId)
        if (located && !located.track.locked) delete located.item.link_group_id
      })
    })
  },
  setActiveTake: (itemId, assetId) => commitProject(set, get, project => {
    const located = itemLocation(project, itemId)
    const asset = project.assets[assetId]
    if (!located || !asset || located.track.locked || located.track.type === 'text') return
    const currentAssetId = located.item.asset_id || ''
    const takeIds = uniqueItemIds([...(located.item.take_asset_ids || []), located.item.asset_id || '', assetId])
      .filter(id => Boolean(project.assets[id]))
    located.item.take_asset_ids = takeIds
    located.item.take_states = {
      ...(located.item.take_states || {}),
      ...(currentAssetId ? {
        [currentAssetId]: {
          source_in: located.item.source_in,
          speed: located.item.speed,
        },
      } : {}),
    }
    const nextState = located.item.take_states[assetId]
    located.item.asset_id = assetId
    located.item.name = asset.name
    located.item.source_in = nextState?.source_in ?? 0
    located.item.speed = nextState?.speed ?? 1
    clampItemToSource(project, located.item)
  }),
  beginAIRoundTrip: async (tool, returnMode) => {
    const existingRoundTrip = get().roundTrip
    if (existingRoundTrip && !['completed', 'failed'].includes(existingRoundTrip.status)) {
      set({ error: 'Finish or cancel the current Maestro AI round trip before starting another.' })
      return
    }
    const project = get().project
    const itemId = get().selectedItemId
    const located = project && itemId ? itemLocation(project, itemId) : null
    const asset = located?.item.asset_id ? project?.assets[located.item.asset_id] : null
    if (!project || !itemId || !located || located.track.type !== 'video' || asset?.type !== 'video') {
      set({ error: 'Select a video clip before sending it to Maestro AI.' })
      return
    }
    const saved = await get().saveProject()
    if (!saved) return
    const savedLocated = itemLocation(saved, itemId)
    const savedAsset = savedLocated?.item.asset_id ? saved.assets[savedLocated.item.asset_id] : null
    const sourceSnapshot = editorOperationSourceSnapshot(saved, itemId)
    if (!savedLocated || !savedAsset || !sourceSnapshot) {
      set({ error: 'The selected Editor clip changed while its project was being saved.' })
      return
    }
    const sourceRange = {
      start: sourceSnapshot.source_in,
      end: sourceSnapshot.source_in + sourceSnapshot.duration * sourceSnapshot.speed,
    }
    const operationId = newId('editor-op')
    const clientSubmissionId = newId('submission')
    try {
      await api.createEditorOperation({
        operation_id: operationId,
        client_submission_id: clientSubmissionId,
        workspace: saved.workspace,
        project_id: saved.id,
        project_revision: saved.revision,
        item_id: itemId,
        item_name: savedLocated.item.name,
        tool,
        return_mode: returnMode,
        source_snapshot: sourceSnapshot,
        source_range: sourceRange,
      })
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Could not prepare the Editor AI operation.' })
      return
    }
    const roundTrip: EditorAIRoundTrip = {
      id: operationId,
      clientSubmissionId,
      projectId: saved.id,
      projectRevision: saved.revision,
      projectSignature: editorProjectSignature(saved),
      workspace: saved.workspace,
      itemId,
      itemName: savedLocated.item.name,
      sourceSnapshot,
      sourceRange,
      tool,
      returnMode,
      status: 'armed',
      createdAt: Date.now(),
    }
    persistRoundTrip(roundTrip)
    set({ roundTrip, error: null, playing: false, aiWorkspaceOpen: true })
    startRoundTripReconciliation()

    const studio = useStore.getState()
    const sourcePath = savedAsset.path || savedAsset.name
    const clipEnd = Math.min(
      savedAsset.duration || Number.POSITIVE_INFINITY,
      sourceRange.end,
    )
    if (tool === 'upscale' || tool === 'film_grain' || tool === 'revoice') {
      studio.sendClipToTools(sourcePath, savedAsset.url, tool)
    } else {
      studio.setEditVideo(
        null,
        sourcePath,
        savedAsset.url,
        savedAsset.duration,
        `${savedAsset.width || saved.canvas.width}x${savedAsset.height || saved.canvas.height}`,
      )
      useStore.setState({
        editStartTime: Math.max(0, savedLocated.item.source_in),
        editEndTime: clipEnd,
      })
      studio.setStudioVideoWorkflow(
        tool === 'edit_anything'
          ? 'prompt_edit'
          : tool,
      )
    }
    useStore.getState().setSidebarMode('editor')
    set({ aiWorkspaceOpen: true })
  },
  cancelAIRoundTrip: () => {
    const pending = get().roundTrip
    if (pending && !['completed', 'failed'].includes(pending.status)) {
      void api.transitionEditorOperation(pending.id, {
        client_submission_id: pending.clientSubmissionId,
        ...(pending.claimedJobId ? { job_id: pending.claimedJobId } : {}),
        status: 'cancelled',
      }).catch(() => undefined)
    }
    persistRoundTrip(null)
    set({ roundTrip: null, aiWorkspaceOpen: false })
  },
  completeAIRoundTrip: async outputFile => {
    const pending = get().roundTrip
    if (!pending || pending.status === 'completed') return
    let recoverableAsset: EditorAsset | null = null
    try {
      const outputName = outputFile.replace(/\\/g, '/').split('/').filter(Boolean).at(-1) || outputFile
      const outputResponse = await api.fetchOutputs(0, 0, { workspace: pending.workspace })
      const output = outputResponse.outputs.find(candidate => (
        candidate.name === outputName || candidate.name === outputFile
      ))
      const libraryAsset: EditorAsset = output
        ? libraryAssetFromOutput(output, 'output', pending.workspace)
        : {
            id: newId('library'),
            name: outputName,
            type: 'video',
            origin: 'output',
            workspace: pending.workspace,
            path: outputFile,
            url: api.getFileUrl(outputName, pending.workspace),
            duration: 0,
            width: 0,
            height: 0,
            fps: 0,
            has_audio: true,
          }
      const probe = await api.probeEditorMedia(libraryAsset, pending.workspace)
      const generatedAsset: EditorAsset = {
        ...libraryAsset,
        id: `ai-${pending.id}`,
        type: mediaTypeFromProbe(probe),
        path: probe.path,
        duration: probe.duration,
        width: probe.width,
        height: probe.height,
        fps: probe.fps,
        has_audio: probe.has_audio,
        size: probe.size,
      }
      recoverableAsset = generatedAsset
      set(state => ({
        library: [generatedAsset, ...state.library.filter(asset => asset.id !== generatedAsset.id && asset.name !== generatedAsset.name)],
      }))

      const currentState = get()
      const current = currentState.project
      const preserveForReview = async (reason: string) => {
        const failed: EditorAIRoundTrip = {
          ...pending,
          status: 'failed',
          outputFile,
          reviewRequired: true,
          error: reason,
        }
        persistRoundTrip(failed)
        set(state => ({
          library: [generatedAsset, ...state.library.filter(asset => asset.id !== generatedAsset.id && asset.name !== generatedAsset.name)],
          roundTrip: failed,
          error: reason,
        }))
        void api.transitionEditorOperation(pending.id, {
          client_submission_id: pending.clientSubmissionId,
          ...(pending.claimedJobId ? { job_id: pending.claimedJobId } : {}),
          status: 'needs_review',
          output_file: outputFile,
          error: reason,
          review_reason: reason,
        }).catch(() => undefined)
        await get().refreshProjects()
        void useStore.getState().loadOutputs()
      }

      if (!current || current.id !== pending.projectId || current.workspace !== pending.workspace) {
        await preserveForReview('The Editor project changed while this result was processing. The result is saved in the workspace library for review.')
        return
      }
      const alreadyApplied = itemLocation(current, pending.itemId)?.item.asset_id === generatedAsset.id
      if (alreadyApplied) {
        const completed: EditorAIRoundTrip = {
          ...pending,
          status: 'completed',
          outputFile,
          error: undefined,
          reviewRequired: false,
        }
        persistRoundTrip(completed)
        set(state => ({
          library: [generatedAsset, ...state.library.filter(asset => asset.id !== generatedAsset.id && asset.name !== generatedAsset.name)],
          roundTrip: completed,
          error: null,
        }))
        void api.transitionEditorOperation(pending.id, {
          client_submission_id: pending.clientSubmissionId,
          ...(pending.claimedJobId ? { job_id: pending.claimedJobId } : {}),
          status: 'completed',
          output_file: outputFile,
        }).catch(() => undefined)
        await get().refreshProjects()
        void useStore.getState().loadOutputs()
        return
      }
      const currentSnapshot = editorOperationSourceSnapshot(current, pending.itemId)
      if (!editorOperationSourceMatches(pending.sourceSnapshot, currentSnapshot)) {
        await preserveForReview('The originating clip was replaced, removed, or retimed. The result is saved in the workspace library for review.')
        return
      }

      const timelineChanged = (
        editorProjectSignature(current) !== pending.projectSignature
        || current.revision !== pending.projectRevision
        || currentState.dirty
      )
      const before = cloneProject(current)
      const next = cloneProject(current)
      const located = itemLocation(next, pending.itemId)
      if (!located) {
        await preserveForReview('The originating Editor clip no longer exists. The result is saved in the workspace library for review.')
        return
      }
      next.assets[generatedAsset.id] = generatedAsset
      const originalAssetId = located.item.asset_id || ''
      located.item.take_asset_ids = uniqueItemIds([
        ...(located.item.take_asset_ids || []),
        originalAssetId,
        generatedAsset.id,
      ]).filter(id => Boolean(next.assets[id]))
      const generatedUsesSourceRange = pending.tool === 'upscale'
        || pending.tool === 'film_grain'
        || pending.tool === 'revoice'
      located.item.take_states = {
        ...(located.item.take_states || {}),
        ...(originalAssetId ? {
          [originalAssetId]: {
            source_in: located.item.source_in,
            speed: located.item.speed,
          },
        } : {}),
        [generatedAsset.id]: {
          // Clip tools receive an FFmpeg-staged asset that begins at the
          // selected source range, so preserve playback speed but restart at 0.
          source_in: 0,
          speed: generatedUsesSourceRange ? located.item.speed : 1,
        },
      }
      located.item.ai_history = [
        ...(located.item.ai_history || []).filter(entry => entry.id !== `ai-result-${pending.id}`),
        {
          id: `ai-result-${pending.id}`,
          tool: pending.tool,
          asset_id: generatedAsset.id,
          created_at: Date.now() / 1000,
        },
      ].slice(-100)
      const appliedReturnMode = timelineChanged && pending.returnMode === 'replace'
        ? 'alternate'
        : pending.returnMode
      if (appliedReturnMode === 'replace') {
        located.item.asset_id = generatedAsset.id
        located.item.name = generatedAsset.name
        located.item.source_in = located.item.take_states[generatedAsset.id].source_in
        located.item.speed = located.item.take_states[generatedAsset.id].speed
        clampItemToSource(next, located.item)
      }
      next.updated_at = Date.now() / 1000
      const saved = await api.saveEditorProject(next)
      const completed: EditorAIRoundTrip = {
        ...pending,
        status: 'completed',
        claimedJobId: pending.claimedJobId,
        returnMode: appliedReturnMode,
        outputFile,
        reviewRequired: false,
        error: undefined,
      }
      persistRoundTrip(completed)
      set(state => ({
        ...(state.project?.id === saved.id ? {
          project: saved,
          dirty: false,
          history: [...state.history, before].slice(-HISTORY_LIMIT),
          future: [],
        } : {}),
        library: [generatedAsset, ...state.library.filter(asset => asset.name !== generatedAsset.name)],
        roundTrip: completed,
        error: null,
      }))
      void api.transitionEditorOperation(pending.id, {
        client_submission_id: pending.clientSubmissionId,
        ...(pending.claimedJobId ? { job_id: pending.claimedJobId } : {}),
        status: 'completed',
        output_file: outputFile,
      }).catch(() => undefined)
      await get().refreshProjects()
      void useStore.getState().loadOutputs()
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Maestro AI result could not return to Editor.'
      const failed: EditorAIRoundTrip = {
        ...pending,
        status: 'failed',
        ...(recoverableAsset ? { outputFile, reviewRequired: true } : {}),
        error: message,
      }
      persistRoundTrip(failed)
      set(state => ({
        ...(recoverableAsset ? {
          library: [recoverableAsset, ...state.library.filter(asset => asset.id !== recoverableAsset?.id && asset.name !== recoverableAsset?.name)],
        } : {}),
        roundTrip: failed,
        error: failed.error || null,
      }))
      void api.transitionEditorOperation(pending.id, {
        client_submission_id: pending.clientSubmissionId,
        ...(pending.claimedJobId ? { job_id: pending.claimedJobId } : {}),
        status: recoverableAsset ? 'needs_review' : 'failed',
        ...(recoverableAsset ? { output_file: outputFile, review_reason: message } : {}),
        error: message,
      }).catch(() => undefined)
    }
  },
  deleteSelected: () => {
    const selected = selectedEditorItemIds(get())
    if (selected.length === 0) return
    const ripple = get().ripple
    commitProject(set, get, project => {
      const selectedSet = new Set(selected)
      project.tracks.forEach(track => {
        if (track.locked) return
        const removed = track.items
          .filter(item => selectedSet.has(item.id))
          .sort((left, right) => left.start - right.start)
        if (removed.length === 0) return
        track.items = track.items.filter(item => !selectedSet.has(item.id))
        if (!ripple) return
        track.items.forEach(item => {
          const shift = removed.reduce((total, removedItem) => (
            item.start >= removedItem.start + removedItem.duration - 1e-6
              ? total + removedItem.duration
              : total
          ), 0)
          item.start = Math.max(0, item.start - shift)
        })
      })
    })
    set({ selectedItemId: null, selectedItemIds: [], selectedTrackId: null })
  },
  jumpToEdit: direction => {
    const project = get().project
    if (!project) return
    const frame = 1 / Math.max(1, project.canvas.fps)
    const points = Array.from(new Set([
      ...project.tracks.flatMap(track => (
        track.items.flatMap(item => [item.start, item.start + item.duration])
      )),
      ...(project.markers || []).map(marker => marker.time),
    ].map(point => Number(point.toFixed(6))))).sort((a, b) => a - b)
    const current = get().playhead
    const next = direction > 0
      ? points.find(point => point > current + frame / 2) ?? projectDuration(project)
      : [...points].reverse().find(point => point < current - frame / 2) ?? 0
    set({ playhead: Math.max(0, next), playing: false })
  },
  undo: () => {
    const current = get().project
    const history = get().history
    const previous = history.at(-1)
    if (!current || !previous) return
    set({
      project: { ...cloneProject(previous), revision: current.revision },
      history: history.slice(0, -1),
      future: [cloneProject(current), ...get().future].slice(0, HISTORY_LIMIT),
      dirty: true,
      selectedItemId: null,
      selectedItemIds: [],
      selectedTrackId: null,
      playing: false,
    })
  },
  redo: () => {
    const current = get().project
    const future = get().future
    const next = future[0]
    if (!current || !next) return
    set({
      project: { ...cloneProject(next), revision: current.revision },
      history: [...get().history, cloneProject(current)].slice(-HISTORY_LIMIT),
      future: future.slice(1),
      dirty: true,
      selectedItemId: null,
      selectedItemIds: [],
      selectedTrackId: null,
      playing: false,
    })
  },
  exportProject: async (mode = 'now', options) => {
    if (get().exportJobId) return
    const currentProject = get().project
    if (!currentProject || projectDuration(currentProject) <= 0) {
      set({ error: 'Add media or a title to the timeline before exporting.' })
      return
    }
    if (get().saving) {
      set({ error: 'Wait for the current project save to finish before exporting.' })
      return
    }
    const usedAssetIds = new Set(currentProject.tracks.flatMap(track => (
      track.items.filter(item => !options || options.itemIds.includes(item.id)).flatMap(item => [
        ...(item.asset_id ? [item.asset_id] : []),
        ...(item.graphic?.elements.flatMap(element => element.type === 'image' ? [element.asset_id] : []) || []),
      ])
    )))
    const missing = Object.values(currentProject.assets).filter(asset => (
      asset.missing && usedAssetIds.has(asset.id)
    ))
    if (missing.length > 0) {
      set({
        error: `Relink ${missing.length === 1 ? 'the offline source' : `${missing.length} offline sources`} before exporting: ${missing.slice(0, 3).map(asset => asset.name).join(', ')}`,
      })
      return
    }
    // A clean Editor project already has an authoritative persisted revision.
    // Only save when edits are pending; the API also verifies exact saved
    // content for older clients that submit a project payload directly.
    const project = get().dirty ? await get().saveProject() : get().project
    if (!project) return
    try {
      const result = await api.exportEditorProject(project, mode, options)
      if (Number.isInteger(result.revision)) {
        rememberSavedEditorProject({ ...project, revision: result.revision })
        set(state => (
          state.project?.id === project.id && state.project.workspace === project.workspace
            ? {
                project: {
                  ...state.project,
                  revision: Math.max(state.project.revision || 0, result.revision as number),
                },
              }
            : {}
        ))
      }
      set({ exportJobId: result.job_id, exportProgress: 0, error: null })
      trackEditorJob(
        result.job_id,
        result.status,
        progress => set({ exportProgress: progress }),
        status => {
          const failed = status.status !== 'completed'
          set({
            exportJobId: null,
            exportProgress: failed ? get().exportProgress : 1,
            error: failed ? status.error || status.message || 'Editor export failed' : null,
          })
          if (failed) return
          void (async () => {
            try {
              const serverProject = await api.fetchEditorProject(project.id, project.workspace)
              const outputFile = status.output_files.at(-1) || status.output_files[0]
              const serverRecord = serverProject.exports.find(record => record.filename === outputFile)
                || serverProject.exports[0]
              const fallbackDimensions = editorExportDimensions(project)
              const fallbackUpscaleScale = flashvsrScale(project.export.spatial_upsampling)
              const fallbackRecord: EditorExportRecord | null = outputFile ? {
                id: `export-${result.job_id}`,
                filename: outputFile,
                workspace: project.workspace,
                created_at: Date.now() / 1000,
                duration: projectDuration(project),
                width: fallbackDimensions.width * fallbackUpscaleScale,
                height: fallbackDimensions.height * fallbackUpscaleScale,
                fps: editorExportFps(project),
                codec: options || project.export.format === 'prores4444'
                  ? 'prores4444'
                  : project.export.format === 'prores422' ? 'prores422' : project.export.codec,
                format: options?.format || project.export.format || 'mp4',
                ...(options ? { source_item_ids: options.itemIds } : {}),
                quality: project.export.quality,
                encoder: project.export.encoder,
                spatial_upsampling: project.export.spatial_upsampling,
                film_grain_intensity: project.export.film_grain_intensity,
                film_grain_saturation: project.export.film_grain_saturation,
              } : null
              const record = serverRecord || fallbackRecord
              set(state => {
                if (
                  !state.project
                  || state.project.id !== project.id
                  || state.project.workspace !== project.workspace
                ) return {}
                const currentRevision = state.project.revision || 0
                const lastSavedSnapshot = getSavedEditorProjectSnapshot(state.project)
                const serverSignature = editorSavedProjectSignature(serverProject)
                // We can carry forward an export-history revision while local
                // edits are pending only when the fetched server content
                // exactly matches the last snapshot we know was saved at the
                // current local revision. Otherwise the project may have
                // changed in another client, so keep the old revision and let
                // the next save report that conflict.
                const canAdoptServerRevision = (
                  serverSignature === editorSavedProjectSignature(project)
                  || serverSignature === editorSavedProjectSignature(state.project)
                  || (
                    lastSavedSnapshot?.revision === currentRevision
                    && lastSavedSnapshot.signature === serverSignature
                  )
                )
                if (canAdoptServerRevision) rememberSavedEditorProject(serverProject)
                return {
                  project: {
                    ...state.project,
                    ...(canAdoptServerRevision ? {
                      revision: Math.max(
                        state.project.revision || 0,
                        serverProject.revision || 0,
                      ),
                    } : {}),
                    ...(record ? {
                      exports: [
                        record,
                        ...(state.project.exports || []).filter(entry => entry.filename !== record.filename),
                      ].slice(0, 50),
                    } : {}),
                    updated_at: Math.max(state.project.updated_at, serverProject.updated_at),
                  },
                }
              })
              await Promise.all([get().refreshProjects(), get().refreshLibrary()])
            } catch {
              // The universal queue already contains the successful output;
              // history synchronization is helpful but not render-critical.
              void get().refreshLibrary()
            }
          })()
        },
      )
    } catch (error) {
      set({ error: error instanceof Error ? error.message : 'Editor export failed to start' })
    }
  },
}))

// Reconcile through the durable operation ID. Never infer ownership from a
// newly-created global queue entry, since Studio jobs can be submitted in
// parallel with the Editor round trip.
let roundTripReconciliationTimer: number | null = null
let roundTripReconciliationInFlight = false
let completingRoundTripJobId: string | null = null

async function reconcileRoundTrip(): Promise<void> {
  if (roundTripReconciliationInFlight) return
  const editor = useEditorStore.getState()
  const pending = editor.roundTrip
  if (!pending || ['completed', 'failed'].includes(pending.status)) {
    if (roundTripReconciliationTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(roundTripReconciliationTimer)
      roundTripReconciliationTimer = null
    }
    return
  }
  roundTripReconciliationInFlight = true
  try {
    const operation = await api.fetchEditorOperation(pending.id)
    if (operation.client_submission_id !== pending.clientSubmissionId) {
      const failed: EditorAIRoundTrip = {
        ...pending,
        status: 'failed',
        reviewRequired: true,
        error: 'The recovered Editor operation did not match this browser submission. Its result was not applied.',
      }
      persistRoundTrip(failed)
      useEditorStore.setState({ roundTrip: failed, error: failed.error || null })
      return
    }

    if (operation.status === 'needs_review') {
      const failed: EditorAIRoundTrip = {
        ...pending,
        ...(operation.job_id ? { claimedJobId: operation.job_id } : {}),
        status: 'failed',
        outputFile: operation.output_file || undefined,
        reviewRequired: true,
        error: operation.error || operation.review_reason || 'The result needs review before it can be returned to this clip.',
      }
      persistRoundTrip(failed)
      useEditorStore.setState({ roundTrip: failed, error: failed.error || null })
      return
    }
    if (operation.status === 'failed' || operation.status === 'cancelled') {
      const failed: EditorAIRoundTrip = {
        ...pending,
        ...(operation.job_id ? { claimedJobId: operation.job_id } : {}),
        status: 'failed',
        error: operation.error || (operation.status === 'cancelled'
          ? 'The linked job was cancelled.'
          : 'The linked Maestro AI job failed.'),
      }
      persistRoundTrip(failed)
      useEditorStore.setState({ roundTrip: failed, error: failed.error || null })
      return
    }
    if (operation.status === 'completed') {
      const completed: EditorAIRoundTrip = {
        ...pending,
        ...(operation.job_id ? { claimedJobId: operation.job_id } : {}),
        status: 'completed',
        outputFile: operation.output_file || pending.outputFile,
        error: undefined,
      }
      persistRoundTrip(completed)
      useEditorStore.setState({ roundTrip: completed, error: null })
      return
    }

    const nextStatus: EditorAIRoundTripStatus = operation.status === 'running'
      ? 'running'
      : operation.status === 'queued'
        ? 'queued'
        : pending.status
    if (pending.claimedJobId !== operation.job_id || pending.status !== nextStatus) {
      const updated: EditorAIRoundTrip = {
        ...pending,
        ...(operation.job_id ? { claimedJobId: operation.job_id } : {}),
        status: nextStatus,
      }
      persistRoundTrip(updated)
      useEditorStore.setState({ roundTrip: updated })
    }
    if (operation.status === 'result_ready') {
      if (!operation.output_file) {
        const error = operation.error || 'The linked job completed without returning a media file.'
        const failed: EditorAIRoundTrip = { ...pending, status: 'failed', error }
        persistRoundTrip(failed)
        useEditorStore.setState({ roundTrip: failed, error })
        if (operation.job_id) {
          void api.transitionEditorOperation(pending.id, {
            client_submission_id: pending.clientSubmissionId,
            job_id: operation.job_id,
            status: 'failed',
            error,
          }).catch(() => undefined)
        }
      } else if (operation.job_id && completingRoundTripJobId !== operation.job_id) {
        completingRoundTripJobId = operation.job_id
        const current = useEditorStore.getState().roundTrip
        if (current && current.id === pending.id && current.claimedJobId !== operation.job_id) {
          const updated = { ...current, claimedJobId: operation.job_id, status: 'running' as const }
          persistRoundTrip(updated)
          useEditorStore.setState({ roundTrip: updated })
        }
        void useEditorStore.getState().completeAIRoundTrip(operation.output_file)
          .finally(() => { completingRoundTripJobId = null })
      }
    }
  } catch {
    // Reload recovery is best-effort while the app server reconnects. Keep the
    // durable operation and retry on the next poll.
  } finally {
    roundTripReconciliationInFlight = false
  }
}

function startRoundTripReconciliation(): void {
  if (typeof window === 'undefined' || roundTripReconciliationTimer !== null) return
  void reconcileRoundTrip()
  roundTripReconciliationTimer = window.setInterval(() => { void reconcileRoundTrip() }, 1800)
}

// A renamed or moved gallery folder: the server already rewrote the saved
// project, so follow it in memory too — otherwise the next save (or the
// workspace-switch save in initialize) would recreate the old folder.
function rebaseEditorAsset(asset: EditorAsset, from: string, to: string): EditorAsset {
  const workspace = asset.workspace ? rebaseWorkspaceName(asset.workspace, from, to) : asset.workspace
  const url = asset.url ? rebaseWorkspaceUrl(asset.url, from, to) : asset.url
  return workspace === asset.workspace && url === asset.url ? asset : { ...asset, workspace, url }
}

if (typeof window !== 'undefined') {
  window.addEventListener(WORKSPACE_RELOCATED_EVENT, event => {
    const detail = (event as CustomEvent<{ from?: string; to?: string }>).detail
    if (!detail?.from || !detail.to) return
    const { from, to } = detail
    useEditorStore.setState(state => ({
      workspace: rebaseWorkspaceName(state.workspace, from, to),
      library: state.library.map(asset => rebaseEditorAsset(asset, from, to)),
      project: state.project ? {
        ...state.project,
        workspace: rebaseWorkspaceName(state.project.workspace, from, to),
        assets: Object.fromEntries(Object.entries(state.project.assets || {}).map(
          ([id, asset]) => [id, rebaseEditorAsset(asset, from, to)])),
      } : state.project,
    }))
  })
}

export { projectDuration }
