import { useState, useCallback, useEffect, useRef } from 'react'
import { ChevronDown, ChevronRight, RotateCcw, Check, Download, Trash2, Cpu, RefreshCw, Loader2, FolderOpen, Plus, HardDrive, X } from 'lucide-react'
import type { ModelFolderCandidate } from '../../types'
import { MemorySettingsPanel } from './MemorySettingsPanel'
import { ComfyUISettingsPanel } from './ComfyUISettingsPanel'
import { useStore, getModelGroupsForVisibilityScope } from '../../stores/useStore'
import { MODEL_VISIBILITY_GROUPS, isModelEnabledInScope, type ModelVisibilityScope } from '../../lib/modelVisibility'
import { modelNameForContext } from '../../lib/modelDisplay'
import { modelDeleteConfirmationMessage } from '../../lib/modelDelete'
import * as api from '../../api/client'
import type { ModelDef, GenerationPreviewMode, GenerationPreviewSupport } from '../../types'
import { FAMILIES, resolveVariant, onOsThemeChange, type FamilyId, type ThemeMode } from '../../lib/theme'

const profileLabels: Record<string, string> = {
  '1': 'Profile 1: Prefer VRAM residency',
  '2': 'Profile 2: Pin host models, stream GPU weights',
  '3': 'Profile 3: Prefer VRAM, pin main model',
  '3.5': 'Profile 3.5: Prefer VRAM, limit host pinning',
  '4': 'Profile 4: Partial residency and host pinning',
  '4.5': 'Profile 4.5: Partial residency, serial transfers',
  '5': 'Profile 5: Stream weights, minimal host pinning',
}

const quantizationOptions = [
  { value: 'int8', label: 'INT8' },
  { value: 'fp8', label: 'FP8' },
  { value: 'bf16', label: 'BF16' },
]

const vaeOptions = [
  { value: 0, label: 'Auto' },
  { value: 1, label: 'Full (Fast, High VRAM)' },
  { value: 2, label: 'Medium Tiling' },
  { value: 3, label: 'Aggressive Tiling (Low VRAM)' },
]

const compileOptions = [
  { value: '', label: 'None' },
  { value: 'transformer', label: 'Transformer' },
]

const videoCodecOptions = [
  { value: 'libx264_8', label: 'H.264 Quality 8' },
  { value: 'libx264_10', label: 'H.264 Quality 10' },
  { value: 'libx264_lossless', label: 'H.264 Lossless' },
  { value: 'libx265_8', label: 'H.265 CRF 8' },
  { value: 'libx265_28', label: 'H.265 CRF 28 (Fast)' },
  { value: 'h264_nvenc', label: 'H.264 NVIDIA (CPU fallback)' },
  { value: 'hevc_nvenc', label: 'H.265 NVIDIA (CPU fallback)' },
]

const imageCodecOptions = [
  { value: 'jpeg_95', label: 'JPEG 95%' },
  { value: 'jpeg_85', label: 'JPEG 85%' },
  { value: 'jpeg_70', label: 'JPEG 70%' },
  { value: 'png', label: 'PNG (Lossless)' },
  { value: 'webp_95', label: 'WebP 95%' },
  { value: 'webp_85', label: 'WebP 85%' },
  { value: 'webp_lossless', label: 'WebP Lossless' },
]

// Family collapse state persists so "collapse the families I never use"
// (issue #14) sticks across sessions — unlike the mode groups, which are
// navigational and reset each visit.
const COLLAPSED_FAMILIES_KEY = 'maestro-collapsed-model-families'
const MODEL_MEDIA_GROUPS = [
  { id: 'video', label: 'Video' },
  { id: 'image', label: 'Image' },
  { id: 'audio', label: 'Audio' },
] as const
type ModelMedia = typeof MODEL_MEDIA_GROUPS[number]['id']

function ModelVisibilitySection() {
  const models = useStore(s => s.models)
  const families = useStore(s => s.families)
  const enabledModels = useStore(s => s.enabledModels)
  const overrides = useStore(s => s.modelVisibilityOverrides)
  const showExperimental = useStore(s => s.servicesConfig?.show_experimental ?? false)
  const toggleModelEnabled = useStore(s => s.toggleModelEnabled)
  const resetEnabledModels = useStore(s => s.resetEnabledModels)
  const setAllModelsEnabled = useStore(s => s.setAllModelsEnabled)
  const setModelsEnabled = useStore(s => s.setModelsEnabled)
  const loadModels = useStore(s => s.loadModels)
  // Mature Mode gate: nsfw_only models are hidden from this list when
  // Mature Mode is off. When the user enables Mature Mode (via the
  // Services panel), updateServicesConfig auto-adds them to
  // enabledModels — they appear here pre-checked and ready to use.
  const nsfwMode = useStore(s => s.servicesConfig?.nsfw_mode ?? false)
  const modelVisibilityFocus = useStore(s => s.modelVisibilityFocus)
  const clearModelVisibilityFocus = useStore(s => s.clearModelVisibilityFocus)
  // Root stays discoverable; media and workflow groups start collapsed.
  const [open, setOpen] = useState(true)
  const [expandedMedia, setExpandedMedia] = useState<Set<ModelMedia>>(new Set())
  const [expandedModes, setExpandedModes] = useState<Set<ModelVisibilityScope>>(new Set())
  const [deleting, setDeleting] = useState<string | null>(null)
  // Model pre-downloads in flight (click on the download icon). Byte-level
  // progress shows in the global DownloadStatusBanner; this set only drives
  // the per-row spinner and the completion refresh.
  const [downloading, setDownloading] = useState<Set<string>>(new Set())
  const [downloadErrors, setDownloadErrors] = useState<Record<string, string>>({})
  const [downloadStatuses, setDownloadStatuses] = useState<Record<string, api.ModelDownloadSnapshot>>({})
  const [cancellingModels, setCancellingModels] = useState<Set<string>>(new Set())
  const [cancelErrors, setCancelErrors] = useState<Record<string, string>>({})
  const refreshedCompletedModels = useRef(new Set<string>())
  const sectionRef = useRef<HTMLDivElement>(null)

  // Poll download status while any model download is in flight. Also runs
  // once on mount so a download started before the drawer was closed and
  // reopened picks its spinner back up.
  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      try {
        const { downloads } = await api.fetchModelDownloads()
        if (cancelled) return
        const active = new Set<string>()
        const errors: Record<string, string> = {}
        for (const [mt, d] of Object.entries(downloads)) {
          if (d.status === 'downloading' || d.status === 'cancelling') active.add(mt)
          else if (d.status === 'failed' && d.error) errors[mt] = d.error
        }
        setDownloadStatuses(downloads)
        setDownloading(prev => {
          if (prev.size === active.size && [...prev].every(mt => active.has(mt))) return prev
          return active
        })
        setCancellingModels(prev => {
          const next = new Set([...prev].filter(mt => active.has(mt)))
          return next.size === prev.size ? prev : next
        })
        setDownloadErrors(errors)
        // Refresh only models whose own transfer completed. A cancelled
        // sibling or an old completion record must not look like success.
        const completed = Object.entries(downloads).some(([mt, status]) => {
          const model = models.find(candidate => candidate.model_type === mt)
          if (status.status !== 'completed' || !model || model.is_downloaded === true
            || refreshedCompletedModels.current.has(mt)) return false
          refreshedCompletedModels.current.add(mt)
          return true
        })
        if (completed) void loadModels({ catalogOnly: true })
      } catch { /* endpoint unavailable — ignore */ }
    }
    tick()
    const interval = downloading.size > 0 ? setInterval(tick, 2000) : null
    return () => {
      cancelled = true
      if (interval !== null) clearInterval(interval)
    }
  }, [downloading.size, loadModels, models])

  const handleDownload = useCallback(async (modelType: string) => {
    refreshedCompletedModels.current.delete(modelType)
    setDownloadErrors(prev => { const next = { ...prev }; delete next[modelType]; return next })
    setCancelErrors(prev => { const next = { ...prev }; delete next[modelType]; return next })
    setDownloadStatuses(prev => ({
      ...prev,
      [modelType]: { ...prev[modelType], status: 'downloading', error: null },
    }))
    setDownloading(prev => new Set(prev).add(modelType))
    try {
      const result = await api.downloadModel(modelType)
      setDownloadStatuses(prev => ({
        ...prev,
        [modelType]: { ...prev[modelType], status: result.status, error: null },
      }))
      if (result.status === 'downloading' || result.status === 'cancelling') {
        // A mount-time status poll can finish with an old empty snapshot while
        // the POST is starting. Re-arm polling after the server acknowledges it.
        setDownloading(prev => new Set(prev).add(modelType))
        if (result.status === 'cancelling') {
          setCancellingModels(prev => new Set(prev).add(modelType))
        }
      } else {
        setDownloading(prev => { const next = new Set(prev); next.delete(modelType); return next })
        setCancellingModels(prev => { const next = new Set(prev); next.delete(modelType); return next })
        if (result.status === 'completed') void loadModels({ catalogOnly: true })
        if (result.status === 'failed') {
          setDownloadErrors(prev => ({ ...prev, [modelType]: 'Download failed' }))
        }
      }
    } catch (e) {
      console.error('Download start failed:', e)
      const message = e instanceof Error ? e.message : String(e)
      setDownloading(prev => { const next = new Set(prev); next.delete(modelType); return next })
      setDownloadStatuses(prev => ({
        ...prev,
        [modelType]: { ...prev[modelType], status: 'failed', error: message, cancellable: false },
      }))
      setDownloadErrors(prev => ({ ...prev, [modelType]: message }))
    }
  }, [loadModels])

  const handleCancelDownload = useCallback(async (modelType: string) => {
    setCancelErrors(prev => { const next = { ...prev }; delete next[modelType]; return next })
    setCancellingModels(prev => new Set(prev).add(modelType))
    try {
      const result = await api.cancelModelDownload(modelType)
      if (result.status === 'cancelling') return
      setCancellingModels(prev => { const next = new Set(prev); next.delete(modelType); return next })
      setDownloading(prev => { const next = new Set(prev); next.delete(modelType); return next })
      setDownloadStatuses(prev => ({
        ...prev,
        [modelType]: {
          ...prev[modelType], status: result.status, error: null, cancellable: false,
        },
      }))
      if (result.status === 'completed') void loadModels({ catalogOnly: true })
      if (result.status === 'failed') {
        setDownloadErrors(prev => ({ ...prev, [modelType]: 'Download failed while cancellation was pending' }))
      }
    } catch (e) {
      setCancellingModels(prev => { const next = new Set(prev); next.delete(modelType); return next })
      setCancelErrors(prev => ({
        ...prev,
        [modelType]: e instanceof Error ? e.message : String(e),
      }))
    }
  }, [loadModels])

  // The picker opens both levels so its requested workflow is visible.
  useEffect(() => {
    if (!modelVisibilityFocus) return
    setOpen(true)
    setExpandedMedia(prev => new Set(prev).add(modelVisibilityFocus.split(':')[0] as ModelMedia))
    setExpandedModes(prev => new Set(prev).add(modelVisibilityFocus))
    requestAnimationFrame(() => {
      const group = sectionRef.current?.querySelector(`[data-model-visibility-scope="${modelVisibilityFocus}"]`)
      ;(group ?? sectionRef.current)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    })
    clearModelVisibilityFocus()
  }, [modelVisibilityFocus, clearModelVisibilityFocus])

  const toggleMedia = (media: ModelMedia) => {
    setExpandedMedia(prev => {
      const next = new Set(prev)
      if (next.has(media)) next.delete(media)
      else next.add(media)
      return next
    })
  }

  const toggleMode = (mode: ModelVisibilityScope) => {
    setExpandedModes(prev => {
      const next = new Set(prev)
      if (next.has(mode)) next.delete(mode)
      else next.add(mode)
      return next
    })
  }

  // Collapsed family groups, keyed "mode:familyId", persisted (issue #14).
  const [collapsedFamilies, setCollapsedFamilies] = useState<Set<string>>(() => {
    try {
      const raw = localStorage.getItem(COLLAPSED_FAMILIES_KEY)
      return raw ? new Set(JSON.parse(raw) as string[]) : new Set()
    } catch { return new Set() }
  })
  const toggleFamily = (key: string) => {
    setCollapsedFamilies(prev => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      try { localStorage.setItem(COLLAPSED_FAMILIES_KEY, JSON.stringify([...next])) } catch { /* ignore */ }
      return next
    })
  }

  const handleDelete = useCallback(async (modelType: string) => {
    setDeleting(modelType)
    try {
      const preview = await api.fetchModelDeletePreview(modelType)
      if (!preview.can_delete) {
        const blocked = preview.blocked_files.map(file => `${file.path}: ${file.reason}`).join('\n')
        throw new Error(blocked || 'The model files are unsafe to delete.')
      }
      if (preview.deletable_bytes <= 0) {
        const message = preview.skipped_linked.length
          ? `No model files can be deleted here. The available copy is in a linked read-only model folder: ${preview.skipped_linked.join(', ')}`
          : 'No safe local model files are available to delete.'
        window.alert(message)
        return
      }
      if (!window.confirm(modelDeleteConfirmationMessage(preview))) return
      const result = await api.deleteModel(modelType, {
        preview_token: preview.preview_token,
        acknowledge_shared: true,
        expected_affected_models: preview.affected_models.map(model => model.model_type),
      })
      // Refresh models to update download status
      await loadModels()
      if (result.errors?.length) {
        throw new Error(`Partially deleted ${result.deleted.length} file(s). ${result.errors.join('; ')}`)
      }
    } catch (e) {
      console.error('Delete failed:', e)
      window.alert(e instanceof Error ? e.message : String(e))
    } finally {
      setDeleting(null)
    }
  }, [loadModels])

  const visibleModels = models.filter(m => !m.nsfw_only || nsfwMode)
  const modeLabels = MODEL_VISIBILITY_GROUPS.filter(group => group.scope !== 'video:inpaint' || showExperimental)
  const modelsByMode = new Map(modeLabels.map(({ scope }) => [scope,
    getModelGroupsForVisibilityScope(scope, families, visibleModels).map(({ family, models: familyModels }) => ({
      familyId: family.id, familyLabel: family.label, models: familyModels,
    })),
  ]))
  const enabledInMode = (model: ModelDef, mode: ModelVisibilityScope) => (
    isModelEnabledInScope(model.model_type, enabledModels, overrides, mode)
  )
  const enabledIds = new Set(modeLabels.flatMap(({ scope }) => (
    (modelsByMode.get(scope) ?? []).flatMap(group => group.models.filter(model => enabledInMode(model, scope)).map(model => model.model_type))
  )))
  const enabledCount = enabledIds.size
  const totalCount = new Set([...modelsByMode.values()].flatMap(groups => groups.flatMap(group => group.models.map(model => model.model_type)))).size
  const downloadedCount = visibleModels.filter(m => m.is_downloaded).length

  return (
    <div ref={sectionRef} className="scroll-mt-2">
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1.5 text-[11px] text-text-secondary uppercase tracking-wider font-medium hover:text-text-primary transition-colors w-full"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        <span className="flex-1 text-left">Enabled Models</span>
        <span className="text-[10px] text-text-muted font-normal normal-case flex items-center gap-1.5">
          {enabledCount}/{totalCount}
          <span className="text-text-muted">|</span>
          <span className="flex items-center gap-0.5">
            <Download size={9} />
            {downloadedCount}
          </span>
        </span>
      </button>

      {open && (
      <div className="mt-3 space-y-3">
      <p className="text-[11px] leading-relaxed text-text-muted">Choose the models shown in each mode. Visibility is separate for each mode; downloads are shared.</p>
      <div className="flex gap-2">
        <button
          onClick={() => resetEnabledModels()}
          title="Reset all model choices to defaults. No model files are deleted."
          className="flex items-center gap-1 px-2 py-1 text-[10px] border border-border rounded text-text-secondary hover:text-text-primary hover:border-border-light transition-colors"
        >
          <RotateCcw size={10} />
          Reset
        </button>
        <button
          onClick={() => setAllModelsEnabled(true)}
          className="px-2 py-1 text-[10px] border border-border rounded text-text-secondary hover:text-text-primary hover:border-border-light transition-colors"
        >
          All
        </button>
        <button
          onClick={() => setAllModelsEnabled(false)}
          className="px-2 py-1 text-[10px] border border-border rounded text-text-secondary hover:text-text-primary hover:border-border-light transition-colors"
        >
          None
        </button>
      </div>

      {MODEL_MEDIA_GROUPS.map(media => {
        const mediaModes = modeLabels.filter(({ scope }) => (
          scope.startsWith(`${media.id}:`) && (modelsByMode.get(scope)?.length ?? 0) > 0
        ))
        if (mediaModes.length === 0) return null
        // A checkpoint shared by workflows counts only once at the media level.
        const mediaModels = new Map(mediaModes.flatMap(({ scope }) => (
          (modelsByMode.get(scope) ?? []).flatMap(group => group.models.map(model => [model.model_type, model] as const))
        )))
        const mediaEnabled = new Set(mediaModes.flatMap(({ scope }) => (
          (modelsByMode.get(scope) ?? []).flatMap(group => group.models.filter(model => enabledInMode(model, scope)).map(model => model.model_type))
        ))).size
        const mediaDownloaded = [...mediaModels.values()].filter(model => model.is_downloaded).length
        const mediaExpanded = expandedMedia.has(media.id)
        return (
          <div key={media.id} data-model-visibility-media={media.id}>
            <button
              aria-label={media.label}
              aria-expanded={mediaExpanded}
              onClick={() => toggleMedia(media.id)}
              className="flex items-center gap-1.5 w-full text-left"
            >
              {mediaExpanded ? <ChevronDown size={12} className="text-text-muted shrink-0" /> : <ChevronRight size={12} className="text-text-muted shrink-0" />}
              <span className="text-xs text-text-primary font-medium">{media.label}</span>
              <span className="text-[10px] text-text-muted ml-auto">
                {mediaEnabled}/{mediaModels.size}
                {mediaDownloaded > 0 && (
                  <span className="ml-1 text-indicator-success">
                    ({mediaDownloaded} <Download size={8} className="inline -mt-0.5" />)
                  </span>
                )}
              </span>
            </button>
            {mediaExpanded && (
              <div className="mt-2 ml-3 space-y-3">
                {mediaModes.map(({ scope: mode, label }) => {
                  const groups = modelsByMode.get(mode) ?? []
                  if (groups.length === 0) return null
                  const modeModels = groups.flatMap(g => g.models)
                  const modeEnabled = modeModels.filter(m => enabledInMode(m, mode)).length
                  const modeDownloaded = modeModels.filter(m => m.is_downloaded).length
                  const isExpanded = expandedModes.has(mode)

                  return (
                    <div key={mode} data-model-visibility-scope={mode} className="scroll-mt-2">
                      <button
                        aria-label={label}
                        aria-expanded={isExpanded}
                        onClick={() => toggleMode(mode)}
                        className="flex items-center gap-1.5 w-full text-left"
                      >
                        {isExpanded ? <ChevronDown size={11} className="text-text-muted shrink-0" /> : <ChevronRight size={11} className="text-text-muted shrink-0" />}
                        <span className="text-xs text-text-primary font-medium">{label.split(' · ')[1]}</span>
                        <span className="text-[10px] text-text-muted ml-auto">
                          {modeEnabled}/{modeModels.length}
                          {modeDownloaded > 0 && (
                            <span className="ml-1 text-indicator-success">
                              ({modeDownloaded} <Download size={8} className="inline -mt-0.5" />)
                            </span>
                          )}
                        </span>
                      </button>

                      {isExpanded && (
                        <div className="mt-1.5 ml-4 space-y-0.5">
                          {groups.map(group => {
                            const famKey = `${mode}:${group.familyId}`
                            const famCollapsed = collapsedFamilies.has(famKey)
                            const famEnabled = group.models.filter(m => enabledInMode(m, mode)).length
                            const famAllEnabled = famEnabled === group.models.length && group.models.length > 0
                            // Single-family modes render flat — a header would be noise.
                            const showFamilyHeader = groups.length > 1
                            return (
                            <div key={group.familyId}>
                              {showFamilyHeader && (
                                <div className="flex items-center gap-1.5 mt-2 mb-1">
                                  {/* Tri-state family toggle: checked = all enabled,
                                      indeterminate = some. Click enables the rest,
                                      or disables the whole family when all are on. */}
                                  <input
                                    type="checkbox"
                                    checked={famAllEnabled}
                                    ref={el => { if (el) el.indeterminate = famEnabled > 0 && !famAllEnabled }}
                                    onChange={() => setModelsEnabled(group.models.map(m => m.model_type), !famAllEnabled, mode)}
                                    className="w-3 h-3 rounded border-border bg-bg-tertiary accent-accent-blue shrink-0"
                                    title={famAllEnabled ? `Disable all ${group.familyLabel} models` : `Enable all ${group.familyLabel} models`}
                                  />
                                  <button
                                    onClick={() => toggleFamily(famKey)}
                                    className="flex items-center gap-1 flex-1 min-w-0 text-left"
                                  >
                                    {famCollapsed
                                      ? <ChevronRight size={10} className="text-text-muted shrink-0" />
                                      : <ChevronDown size={10} className="text-text-muted shrink-0" />}
                                    <span className="text-[10px] text-text-muted uppercase tracking-wider truncate">{group.familyLabel}</span>
                                    <span className="text-[9px] text-text-muted ml-auto shrink-0 tabular-nums">{famEnabled}/{group.models.length}</span>
                                  </button>
                                </div>
                              )}
                              {(!showFamilyHeader || !famCollapsed) && group.models.map(m => (
                                <div
                                  key={m.model_type}
                                  className="flex items-center gap-2 min-h-7 group"
                                >
                                  <label className="flex items-center gap-2 flex-1 min-w-0 cursor-pointer">
                                    <input
                                      type="checkbox"
                                      checked={enabledInMode(m, mode)}
                                      aria-label={`${modelNameForContext(m, mode)} in ${label}`}
                                      onChange={() => toggleModelEnabled(m.model_type, mode)}
                                      className="w-3.5 h-3.5 rounded border-border bg-bg-tertiary accent-accent-blue shrink-0"
                                    />
                                    <span className={`text-xs truncate ${
                                      m.is_downloaded
                                        ? 'text-text-primary'
                                        : 'text-text-muted group-hover:text-text-secondary'
                                    }`}>
                                      {modelNameForContext(m, mode)}
                                    </span>
                                  </label>
                                  {/* Keep download controls outside the checkbox label so
                                      a download click can never toggle model visibility. */}
                                  <div className="flex items-center gap-1 min-h-7 shrink-0">
                                    {cancelErrors[m.model_type]
                                      && downloadStatuses[m.model_type]?.status === 'downloading'
                                      && !cancellingModels.has(m.model_type) && (
                                        <span className="text-[9px] text-red-400" role="alert" title={cancelErrors[m.model_type]}>
                                          Cancel failed
                                        </span>
                                      )}
                                    {downloading.has(m.model_type) ? (
                                      cancellingModels.has(m.model_type) || downloadStatuses[m.model_type]?.status === 'cancelling' ? (
                                        <span className="inline-flex items-center gap-1 text-[10px] text-text-secondary" role="status" aria-live="polite">
                                          <Loader2 size={10} className="animate-spin" /> Cancelling
                                        </span>
                                      ) : downloadStatuses[m.model_type]?.cancellable === true ? (
                                        <button
                                          type="button"
                                          onClick={() => handleCancelDownload(m.model_type)}
                                          className="inline-flex items-center justify-center h-7 w-7 shrink-0 border border-border rounded text-text-secondary hover:text-red-300 hover:border-red-400/60 transition-colors"
                                          title={cancelErrors[m.model_type] || `Cancel download for ${m.name}`}
                                          aria-label={`Cancel download for ${m.name}`}
                                        >
                                          <X size={13} />
                                        </button>
                                      ) : (
                                        <span className="inline-flex items-center gap-1 text-[10px] text-text-muted" role="status" aria-label={`Downloading ${m.name}`}>
                                          <Loader2 size={10} className="text-accent-blue animate-spin" /> Downloading
                                        </span>
                                      )
                                    ) : downloadStatuses[m.model_type]?.status === 'cancelled'
                                      || downloadStatuses[m.model_type]?.status === 'failed' ? (
                                      <>
                                        {downloadStatuses[m.model_type]?.status === 'cancelled' ? (
                                          <span className="text-[10px] text-text-muted shrink-0" role="status">Cancelled</span>
                                        ) : (
                                          <span className="text-[9px] text-red-400" role="alert" title={downloadErrors[m.model_type]}>
                                            Download failed
                                          </span>
                                        )}
                                        <button
                                          type="button"
                                          onClick={() => handleDownload(m.model_type)}
                                          className="inline-flex items-center justify-center h-7 w-7 border border-border rounded text-text-secondary hover:text-accent-blue hover:border-accent-blue/60 transition-colors shrink-0"
                                          title={downloadErrors[m.model_type]
                                            ? `Retry download: ${downloadErrors[m.model_type]}`
                                            : `Retry download for ${m.name}`}
                                          aria-label={`Retry download model files for ${m.name}`}
                                        >
                                          <RefreshCw size={13} />
                                        </button>
                                      </>
                                    ) : m.is_downloaded ? (
                                      <span className="inline-flex items-center gap-1 text-[10px] text-indicator-success" title="Model files are downloaded">
                                        <Check size={10} /> Downloaded
                                      </span>
                                    ) : downloadStatuses[m.model_type]?.status === 'completed' ? (
                                      <span className="inline-flex items-center gap-1 text-[10px] text-indicator-success" role="status">
                                        <Check size={10} /> Complete
                                      </span>
                                    ) : m.architecture === 'mmaudio' ? (
                                      <span className="inline-flex items-center gap-1 text-[10px] text-text-muted" title="Files download when first used">
                                        <Download size={10} /> On first use
                                      </span>
                                    ) : (
                                      <>
                                        {downloadErrors[m.model_type] && (
                                          <span className="text-[9px] text-red-400" role="alert" title={downloadErrors[m.model_type]}>
                                            Download failed
                                          </span>
                                        )}
                                        <button
                                          type="button"
                                          onClick={() => handleDownload(m.model_type)}
                                          className={`inline-flex items-center justify-center h-7 w-7 border border-border rounded transition-colors shrink-0 ${
                                            downloadErrors[m.model_type]
                                              ? 'text-red-300 hover:border-red-400/60'
                                              : 'text-text-secondary hover:text-accent-blue hover:border-accent-blue/60'
                                          }`}
                                          title={downloadErrors[m.model_type]
                                            ? `Retry download: ${downloadErrors[m.model_type]}`
                                            : `Download model files for ${m.name}`}
                                          aria-label={`${downloadErrors[m.model_type] ? 'Retry' : 'Download'} model files for ${m.name}`}
                                        >
                                          {downloadErrors[m.model_type] ? <RefreshCw size={13} /> : <Download size={13} />}
                                        </button>
                                      </>
                                    )}
                                  </div>
                                  {/* Delete button — only for downloaded models */}
                                  {m.is_downloaded && (
                                    <button
                                      onClick={() => handleDelete(m.model_type)}
                                      disabled={deleting === m.model_type || downloading.has(m.model_type)}
                                      className={`p-0.5 rounded transition-colors shrink-0 ${
                                        deleting === m.model_type || downloading.has(m.model_type)
                                          ? 'text-text-muted cursor-wait'
                                          : 'text-text-muted opacity-0 group-hover:opacity-100 hover:text-red-400'
                                      }`}
                                      title={`Review shared dependencies before deleting ${m.name}`}
                                    >
                                      <Trash2 size={11} />
                                    </button>
                                  )}
                                </div>
                              ))}
                            </div>
                            )
                          })}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        )
      })}
    </div>
      )}
    </div>
  )
}

function LinkedModelFoldersSection() {
  const systemConfig = useStore(s => s.systemConfig)
  const loadSystemConfig = useStore(s => s.loadSystemConfig)
  const loadModels = useStore(s => s.loadModels)
  const [open, setOpen] = useState(false)
  const [candidates, setCandidates] = useState<ModelFolderCandidate[] | null>(null)
  const [scanning, setScanning] = useState(false)
  const [saving, setSaving] = useState(false)
  const [manualPath, setManualPath] = useState('')
  const [error, setError] = useState<string | null>(null)

  const folders = systemConfig?.model_folders ?? []

  // Direct API call (not the store action) so backend validation errors
  // ("Folder does not exist: ...") surface here instead of being swallowed.
  // Returns success so callers can decide what to reset.
  const save = async (next: string[]): Promise<boolean> => {
    if (saving) return false
    setSaving(true)
    setError(null)
    try {
      await api.updateSystemConfig({ model_folders: next })
      await loadSystemConfig()
      // Applied live server-side — refresh so downloaded badges light up.
      await loadModels()
      return true
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save folders')
      return false
    } finally {
      setSaving(false)
    }
  }

  const scan = async () => {
    setScanning(true)
    setError(null)
    try {
      const res = await api.scanModelFolders()
      setCandidates(res.candidates)
      if (res.candidates.length === 0) setError('No other Pinokio apps with a ckpts folder found')
    } catch {
      setError('Scan failed')
    } finally {
      setScanning(false)
    }
  }

  const addFolder = async (path: string) => {
    if (saving) return
    // Tolerate Windows Explorer "Copy as path" quoting.
    const p = path.trim().replace(/^["']+|["']+$/g, '').trim()
    if (!p || folders.includes(p)) return
    const ok = await save([...folders, p])
    // Keep the typed path visible on failure so the user can correct it.
    if (ok) setManualPath('')
  }

  return (
    <div>
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1.5 text-[11px] text-text-secondary uppercase tracking-wider font-medium hover:text-text-primary transition-colors w-full"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        <span className="flex-1 text-left">Linked Model Folders</span>
        <span className="text-[10px] text-text-muted font-normal normal-case">{folders.length} linked</span>
      </button>

      {open && (
        <div className="mt-3 space-y-3">
          <p className="text-[10px] text-text-muted leading-relaxed">
            Search other apps&apos; model folders for checkpoints you already have — e.g. an existing
            Wan2GP install — instead of re-downloading them. Linked folders are read-only:
            new downloads always go to Maestro&apos;s own ckpts folder.
          </p>

          {folders.length > 0 && (
            <div className="space-y-1">
              {folders.map(f => (
                <div key={f} className="flex items-center gap-2 group">
                  <FolderOpen size={11} className="text-text-secondary shrink-0" />
                  <span className="flex-1 text-[11px] text-text-primary truncate" title={f}>{f}</span>
                  <button
                    onClick={() => save(folders.filter(x => x !== f))}
                    disabled={saving}
                    className="p-1 rounded text-text-muted opacity-0 group-hover:opacity-100 hover:text-red-400 transition-colors shrink-0"
                    title="Unlink folder (files are not deleted)"
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              ))}
            </div>
          )}

          <div className="flex gap-2">
            <button
              onClick={scan}
              disabled={scanning || saving}
              className="flex items-center gap-1 px-2 py-1 text-[10px] border border-border rounded text-text-secondary hover:text-text-primary hover:border-border-light transition-colors disabled:opacity-50"
            >
              {scanning ? <Loader2 size={10} className="animate-spin" /> : <RefreshCw size={10} />}
              Scan Pinokio apps
            </button>
          </div>

          {candidates && candidates.filter(c => !c.linked && !folders.includes(c.path)).length > 0 && (
            <div className="space-y-1">
              {candidates.filter(c => !c.linked && !folders.includes(c.path)).map(c => (
                <div key={c.path} className="flex items-center gap-2">
                  <button
                    onClick={() => addFolder(c.path)}
                    disabled={saving}
                    className="p-1 rounded text-accent-blue hover:text-accent-blue-hover shrink-0 disabled:opacity-50"
                    title={`Link ${c.path}`}
                  >
                    <Plus size={12} />
                  </button>
                  <div className="flex-1 min-w-0">
                    <div className="text-[11px] text-text-primary truncate">{c.app}</div>
                    <div className="text-[10px] text-text-muted truncate" title={c.path}>
                      {c.files} files, {c.folders} folders{c.size_gb > 0 ? `, ~${c.size_gb} GB` : ''}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="flex gap-1.5">
            <input
              type="text"
              value={manualPath}
              onChange={e => setManualPath(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && addFolder(manualPath)}
              placeholder="Or paste a folder path..."
              className="flex-1 bg-bg-tertiary border border-border rounded px-2 py-1 text-[11px] text-text-primary focus:outline-none focus:border-accent-blue"
            />
            <button
              onClick={() => addFolder(manualPath)}
              disabled={saving || !manualPath.trim()}
              className="px-2 py-1 text-[10px] border border-border rounded text-text-secondary hover:text-text-primary hover:border-border-light transition-colors disabled:opacity-50"
            >
              Add
            </button>
          </div>

          {error && <p className="text-[10px] text-red-400">{error}</p>}
        </div>
      )}
    </div>
  )
}

function SelectField({ label, value, options, onChange }: {
  label: string
  value: string | number
  options: { value: string | number; label: string; disabled?: boolean }[]
  onChange: (val: string) => void
}) {
  return (
    <div>
      <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5 block">
        {label}
      </label>
      <select
        value={value}
        onChange={e => onChange(e.target.value)}
        className="w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
      >
        {options.map(opt => (
          <option key={opt.value} value={opt.value} disabled={opt.disabled}>{opt.label}</option>
        ))}
      </select>
    </div>
  )
}

function ThemeSection() {
  const prefs = useStore(s => s.themePrefs)
  const setThemeMode = useStore(s => s.setThemeMode)
  const setThemeFamily = useStore(s => s.setThemeFamily)
  // Re-render when the OS flips its scheme while in auto mode so the
  // swatch and hint track the effective variant.
  const [, setOsTick] = useState(0)
  useEffect(() => onOsThemeChange(() => setOsTick(n => n + 1)), [])

  const family = FAMILIES.find(f => f.id === prefs.family) ?? FAMILIES[0]
  const variant = resolveVariant(prefs)
  // Swatch previews the variant the mode currently resolves to, so
  // toggling Dark/Light/Auto updates the preview immediately.
  const swatch = family[variant].swatch
  const modes: { value: ThemeMode; label: string }[] = [
    { value: 'dark', label: 'Dark' },
    { value: 'light', label: 'Light' },
    { value: 'auto', label: 'Auto' },
  ]

  return (
    <div className="space-y-3">
      <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Appearance</h3>
      <div>
        <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5 block">
          Mode
        </label>
        <div className="flex rounded-lg border border-border overflow-hidden">
          {modes.map(m => (
            <button
              key={m.value}
              onClick={() => setThemeMode(m.value)}
              className={`flex-1 px-3 py-1.5 text-xs transition-colors ${
                prefs.mode === m.value
                  ? 'bg-accent-blue text-white'
                  : 'bg-bg-tertiary text-text-secondary hover:bg-bg-hover'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        {prefs.mode === 'auto' && (
          <p className="text-[10px] text-text-muted mt-1.5">
            Follows your system's appearance — currently {variant}.
          </p>
        )}
      </div>
      <div>
        <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5 block">
          Theme
        </label>
        <div className="flex items-center gap-2">
          {/* Swatch — three colors stacked horizontally for a quick
              preview of the bg / surface / accent palette of the
              variant currently in effect. */}
          <div className="flex shrink-0 rounded-md overflow-hidden border border-border">
            <div className="w-3 h-7" style={{ background: swatch.bg }} />
            <div className="w-3 h-7" style={{ background: swatch.surface }} />
            <div className="w-3 h-7" style={{ background: swatch.accent }} />
          </div>
          <select
            value={family.id}
            onChange={e => setThemeFamily(e.target.value as FamilyId)}
            className="flex-1 bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
          >
            {FAMILIES.map(f => (
              <option key={f.id} value={f.id}>{f.label}</option>
            ))}
          </select>
        </div>
        <p className="text-[10px] text-text-muted mt-1.5">
          {family.description}
        </p>
      </div>
    </div>
  )
}

/**
 * AutoPerformanceCard — top of the Performance section.
 *
 * Shows the user's detected hardware + the recommended profile in
 * plain English. The toggle controls whether the rest of the
 * Performance + Profiles fields are hidden under "Show advanced
 * settings" (auto on) or shown directly (auto off).
 *
 * State sources:
 *   - servicesConfig.auto_performance — the toggle's value
 *     (loaded once at app boot; updated optimistically on toggle)
 *   - GET /api/v1/system-detect — fetched on mount and on Re-detect
 *     click. Returns hardware + recommendation. Always succeeds; on
 *     systems without CUDA it returns a "no GPU detected" payload.
 *
 * Side effects:
 *   - Toggle ON  → POST /api/v1/system-detect/apply (writes recommended
 *                  values to wgp_config.json + sets auto_performance=true)
 *   - Toggle OFF → PUT  /api/v1/services-config { auto_performance: false }
 *                  (preserves current settings; user is now in manual mode)
 *   - Re-detect  → POST /api/v1/system-detect/apply (re-runs detection,
 *                  applies fresh recommendation. Only enabled when auto is on)
 */
export function AutoPerformanceCard() {
  const servicesConfig = useStore(s => s.servicesConfig)
  const updateServicesConfig = useStore(s => s.updateServicesConfig)
  const loadServicesConfig = useStore(s => s.loadServicesConfig)
  const loadSystemConfig = useStore(s => s.loadSystemConfig)
  // Detect data lives in the store so the rest of the System panel
  // can read it too (e.g. the VRAM coefficient subtext that shows
  // "Max VRAM target: ~19 GB of 24 GB" using the actual VRAM size).
  const detect = useStore(s => s.systemDetect)
  const loadSystemDetect = useStore(s => s.loadSystemDetect)
  const [loading, setLoading] = useState(!detect)
  const [applying, setApplying] = useState(false)
  const [toast, setToast] = useState<string | null>(null)

  const autoOn = !!servicesConfig?.auto_performance

  // Initial fetch on mount. We don't refetch when the toggle changes
  // because the hardware detection itself doesn't change — only the
  // applied config does, and that's reflected in systemConfig. If
  // another mount of the panel already loaded detect into the store,
  // skip the fetch.
  useEffect(() => {
    let alive = true
    loadSystemDetect().finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [loadSystemDetect])

  const showToast = (msg: string) => {
    setToast(msg)
    setTimeout(() => setToast(null), 4000)
  }

  // Toggle ON → call apply endpoint (writes recommendation + sets
  // services.auto_performance=true server-side). Refresh both configs
  // to pick up the new state.
  const handleToggleOn = useCallback(async () => {
    setApplying(true)
    try {
      const res = await api.applySystemDetect()
      await Promise.all([loadServicesConfig(), loadSystemConfig(), loadSystemDetect()])
      if (res.vram_allocator_restart_required) {
        showToast('Auto-tune applied — restart Maestro to activate the memory allocator')
      } else if (res.settings_reload || res.profile_changed) {
        showToast('Auto-tune applied — profile changes take effect on next model load')
      } else {
        showToast('Auto-tune applied')
      }
    } catch (e) {
      console.error('apply failed:', e)
      showToast(e instanceof Error ? e.message : 'Failed to apply auto-tune')
    } finally {
      setApplying(false)
    }
  }, [loadServicesConfig, loadSystemConfig, loadSystemDetect])

  // Toggle OFF → just flip the flag. Preserves current settings so
  // the user has the same config they were just running, just no
  // longer being auto-managed.
  const handleToggleOff = useCallback(async () => {
    setApplying(true)
    try {
      await updateServicesConfig({ auto_performance: false })
      showToast('Auto-tune disabled — settings unchanged, you can edit them manually now')
    } catch (e) {
      console.error('toggle off failed:', e)
    } finally {
      setApplying(false)
    }
  }, [updateServicesConfig])

  // Re-detect = same as toggle-on, just runs the apply again. Useful
  // after a hardware change (new GPU, more RAM) or driver update.
  const handleRedetect = useCallback(async () => {
    setApplying(true)
    try {
      const res = await api.applySystemDetect()
      // Refresh detect payload too via the store — hardware itself
      // may have changed (e.g. user upgraded GPU). Also refresh
      // services + system configs so the rest of the panel reflects
      // the newly-applied recommendation.
      await Promise.all([loadSystemDetect(), loadServicesConfig(), loadSystemConfig()])
      if (res.vram_allocator_restart_required) {
        showToast('Auto-tune applied — restart Maestro to activate the memory allocator')
      } else if (res.settings_reload || res.profile_changed) {
        showToast('Re-detected — profile changes take effect on next model load')
      } else {
        showToast('Re-detected — no settings changed')
      }
    } catch (e) {
      console.error('re-detect failed:', e)
      showToast(e instanceof Error ? e.message : 'Failed to re-detect hardware')
    } finally {
      setApplying(false)
    }
  }, [loadServicesConfig, loadSystemConfig, loadSystemDetect])

  if (loading) {
    return (
      <div className="space-y-3">
        <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Performance</h3>
        <div className="rounded-lg bg-bg-tertiary border border-border p-3 text-xs text-text-muted flex items-center gap-2">
          <Loader2 size={12} className="animate-spin" /> Detecting hardware...
        </div>
      </div>
    )
  }

  const hw = detect?.hardware
  const rec = detect?.recommended
  const cudaOK = !!hw?.cuda_available

  return (
    <div className="space-y-3">
      <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Performance</h3>

      <div className="rounded-lg bg-bg-tertiary border border-border p-3 space-y-2.5">
        {/* Hardware readout — GPU name, VRAM, RAM */}
        <div className="flex items-start gap-2">
          <Cpu size={16} className="text-text-secondary shrink-0 mt-0.5" />
          <div className="min-w-0 flex-1">
            <div className="text-sm text-text-primary truncate" title={hw?.gpu_name || ''}>
              {cudaOK ? hw!.gpu_name : 'No CUDA GPU detected'}
            </div>
            <div className="text-[11px] text-text-muted">
              {cudaOK ? `${hw!.gpu_vram_gb} GB VRAM · ${hw!.ram_gb} GB RAM` : `${hw?.ram_gb ?? 0} GB RAM`}
            </div>
          </div>
        </div>

        {/* Profile readout — only meaningful when auto is on, but always
            visible so users can see what auto WOULD pick before flipping
            the toggle. */}
        {rec && (
          <div className="text-[11px] text-text-secondary leading-snug pl-6" title={rec._recommendation_reason}>
            {autoOn ? '✨ ' : ''}{rec._recommendation_label}
          </div>
        )}

        {rec?._recommendation_details && (
          <details className="text-[11px] text-text-muted pl-6">
            <summary className="cursor-pointer text-text-secondary">What Auto-tune manages</summary>
            <ul className="list-disc pl-4 pt-1 space-y-1">
              {rec._recommendation_details.map(detail => <li key={detail}>{detail}</li>)}
            </ul>
          </details>
        )}

        <div className="text-[11px] text-text-muted leading-relaxed pl-6 space-y-1">
          <p>Profiles describe where model weights live. Each generation can use a different placement based on its checkpoint, window, resolution and references.</p>
          <p>Local learning: {detect?.learning?.completed_renders ?? 0} completed renders across {detect?.learning?.workloads ?? 0} workloads. Choices need repeated matching comparisons with memory headroom.</p>
          {detect?.learning?.last_plan && (
            <details>
              <summary className="cursor-pointer text-text-secondary">
                Last generation: Profile {detect.learning.last_plan.profile}
                {detect.learning.last_plan.transformer_budget_mb > 0
                  ? ` · ${(detect.learning.last_plan.transformer_budget_mb / 1024).toFixed(1)} GB transformer allowance`
                  : ' · model budget defaults'}
              </summary>
              {detect.learning.last_plan.attention_head_split != null && <p>
                Head splitting: {['Off', 'Low', 'Medium', 'High'][detect.learning.last_plan.attention_head_split] ?? 'Unknown'}
                {detect.learning.last_plan.override_attention_head_split ? ' (Auto, for this generation)' : ' (saved setting)'}
              </p>}
              <p>{detect.learning.last_plan.reasons.join(' ')}</p>
              {detect.learning.last_plan.warnings.map(warning => <p className="text-indicator-warning" key={warning}>{warning}</p>)}
              <p>This allowance covers transformer weights. Total VRAM also includes activations, references, decoding and other models.</p>
            </details>
          )}
          <div className="flex gap-3">
            <button className="hover:text-text-primary underline" onClick={() => void loadSystemDetect()}>Refresh learning</button>
            <button className="hover:text-text-primary underline" onClick={async () => {
              try {
                await api.clearTritonCache()
                showToast('Triton cache cleared. Kernels will rebuild as needed.')
              } catch (error) {
                showToast(error instanceof Error ? error.message : 'Could not clear the Triton cache')
              }
            }}>Clear Triton cache</button>
            {(detect?.learning?.completed_renders ?? 0) > 0 && (
              <button className="hover:text-text-primary underline" onClick={async () => {
                try {
                  await api.resetPerformanceLearning()
                  await loadSystemDetect()
                  showToast('Local performance comparisons cleared for this hardware')
                } catch { showToast('Could not clear local comparisons') }
              }}>Clear comparisons</button>
            )}
          </div>
        </div>

        {/* Toggle + Re-detect button row */}
        <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-border/40">
          <div className="flex items-center gap-2">
            <button
              onClick={autoOn ? handleToggleOff : handleToggleOn}
              disabled={applying}
              className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                autoOn ? 'bg-amber-500' : 'bg-bg-tertiary border border-border'
              } ${applying ? 'opacity-50 cursor-wait' : ''}`}
              title={autoOn ? 'Auto-tune is on — click to take manual control' : 'Auto-tune is off — click to enable'}
            >
              <span
                className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white border border-border transition-transform ${
                  autoOn ? 'translate-x-4' : 'translate-x-0.5'
                }`}
              />
            </button>
            <span className="text-xs text-text-secondary">
              Auto-tune {autoOn ? 'on' : 'off'}
            </span>
          </div>
          {/* Re-detect only relevant in auto mode. In manual mode, a
              "Reset to auto-tune" affordance lives at the bottom of the
              advanced section instead, so it's not duplicated. */}
          {autoOn && cudaOK && (
            <button
              onClick={handleRedetect}
              disabled={applying}
              className="text-[11px] text-text-secondary hover:text-text-primary flex items-center gap-1 disabled:opacity-50"
              title="Re-run hardware detection (use after a hardware change or driver update)"
            >
              <RefreshCw size={11} className={applying ? 'animate-spin' : ''} /> Re-detect
            </button>
          )}
        </div>

        {/* Toast — feedback after toggle / re-detect */}
        {toast && (
          <div className="text-[10px] text-indicator-warning bg-amber-500/10 border border-amber-500/30 rounded px-2 py-1.5">
            {toast}
          </div>
        )}
      </div>
    </div>
  )
}

export function SystemSettingsPanel() {
  const systemConfig = useStore(s => s.systemConfig)
  const systemConfigLoading = useStore(s => s.systemConfigLoading)
  const updateConfig = useStore(s => s.updateSystemConfig)
  const servicesConfig = useStore(s => s.servicesConfig)
  const updateServicesConfig = useStore(s => s.updateServicesConfig)
  // Detected VRAM is used in the VRAM coefficient subtext (see below)
  // so the "Max VRAM target: ~X GB of Y GB" line shows real numbers
  // instead of a hardcoded 24 GB. AutoPerformanceCard populates this
  // on mount; if it hasn't fired yet (e.g. user opened Settings →
  // System extremely fast), we fall back to 24 GB.
  const systemDetect = useStore(s => s.systemDetect)
  const [advancedOpen, setAdvancedOpen] = useState(false)

  if (systemConfigLoading && !systemConfig) {
    return <div className="text-xs text-text-muted py-4 text-center">Loading system settings...</div>
  }

  if (!systemConfig) {
    return <div className="text-xs text-text-muted py-4 text-center">Failed to load system settings</div>
  }

  const attentionLabels: Record<string, string> = {
    auto: 'Auto',
    sdpa: 'SDPA',
    sagegp_precise: 'SageGP Precise (Sage2)',
    sagegp_fast: 'SageGP Fast (Sage3)',
    sagegp_adaptive: 'SageGP Adaptive',
  }
  const supportedAttention = systemConfig.attention_modes_available || ['auto', 'sdpa']
  const attentionOptions = supportedAttention.map(m => ({
    value: m,
    label: attentionLabels[m] || m.charAt(0).toUpperCase() + m.slice(1),
  }))

  const profile0Allowed = systemConfig.saved_runtime === 'wangp9905'
    && systemConfig.vram_allocator === 'vmm'
    && systemConfig.profile0_native_available === true
  const profile0CurrentlySelected = [
    systemConfig.video_profile, systemConfig.image_profile, systemConfig.audio_profile,
  ].some(profile => profile === 0)
  const profileOptions = [
    ...(profile0Allowed || profile0CurrentlySelected ? [{
      value: '0',
      label: 'Profile 0: Shared pin pool, automatic CPU compute',
      disabled: !profile0Allowed,
    }] : []),
    ...Object.entries(profileLabels).map(([k, label]) => ({ value: k, label })),
  ]

  const autoOn = !!servicesConfig?.auto_performance

  // Wraps updateConfig so that any change to a Performance / Profile
  // field while auto is ON automatically flips auto OFF. Otherwise
  // the user would think they're editing manually but the auto card
  // would keep claiming "auto-tuned" — confusing and a lie.
  // Auto stays on if the user is just toggling fields *while already
  // in manual mode* (autoOn === false), which is the normal case.
  const updateConfigWithAutoFlip = (partial: Partial<typeof systemConfig>) => {
    updateConfig(partial)
    if (autoOn) {
      updateServicesConfig({ auto_performance: false })
    }
  }

  // Render the Performance + Profiles fields. Used both inside the
  // advanced expander (when auto is on) and inline (when auto is off).
  const renderAdvancedFields = () => (
    <>
      {/* Performance */}
      <div className="space-y-4">
        {!autoOn && (
          <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Performance</h3>
        )}

        <SelectField
          label="Attention Mode"
          value={systemConfig.attention_mode}
          options={attentionOptions}
          onChange={val => updateConfigWithAutoFlip({ attention_mode: val })}
        />
        {supportedAttention.some(mode => mode === 'sagegp_fast' || mode === 'sagegp_adaptive') && (
          <label className="flex items-center gap-2 text-xs text-text-secondary">
            <input
              type="checkbox"
              checked={systemConfig.sagegp_first_step_precise ?? true}
              onChange={event => updateConfigWithAutoFlip({ sagegp_first_step_precise: event.currentTarget.checked })}
            />
            Run the first denoising step in SageGP Precise
          </label>
        )}
        <div>
          <SelectField
            label="Smart Inputs Chunker"
            value={systemConfig.inputs_chunker ?? 'auto'}
            options={[
              { value: 'off', label: 'Off' },
              { value: 'auto', label: 'Auto (when VRAM is tight)' },
              { value: 'on', label: 'Standard' },
              { value: 'extreme', label: 'Extreme (lowest peak VRAM)' },
            ]}
            onChange={value => updateConfig({ inputs_chunker: value as typeof systemConfig.inputs_chunker })}
          />
          <p className="mt-1.5 text-[11px] text-text-muted">
            Splits large attention inputs in supported models. Extreme uses smaller batches of tokens and can take longer.
          </p>
        </div>

        <div>
          <SelectField
            label="Transformer Quantization"
            value={systemConfig.transformer_quantization}
            options={quantizationOptions}
            onChange={val => updateConfigWithAutoFlip({ transformer_quantization: val })}
          />
          {/* FP8 footgun: many models ship only BF16 + INT8 files (no
              FP8 variant). Picking FP8 here silently falls back to
              INT8 for those models — UI says FP8 but you get INT8
              precision. The model name itself is the only place
              that tells you what's actually loaded — e.g. picking
              "LTX-2.3 Distilled FP8 22B" in the model selector loads
              FP8 regardless of this setting. Worth a hint so users
              don't think "I selected FP8 but performance/quality
              feels like INT8 — must be broken." */}
          {systemConfig.transformer_quantization === 'fp8' && (
            <p className="text-[10px] text-indicator-warning mt-1">
              ⚠ Many models ship only BF16 + INT8 files. FP8 silently falls back to INT8 for those.
              For guaranteed FP8, pick a model with "FP8" in its name (e.g. "LTX-2.3 Distilled FP8 22B").
            </p>
          )}
        </div>

        <SelectField
          label="VAE Tiling"
          value={systemConfig.vae_config}
          options={vaeOptions}
          onChange={val => updateConfigWithAutoFlip({ vae_config: Number(val) })}
        />

        <SelectField
          label="Compile"
          value={systemConfig.compile}
          options={compileOptions}
          onChange={val => updateConfigWithAutoFlip({ compile: val })}
        />
      </div>

      <hr className="border-border" />

      {/* Profiles */}
      <div className="space-y-4">
        <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Profiles</h3>
        {systemConfig.saved_runtime === 'wangp9905' && <p className="text-[10px] text-indicator-warning">
          Experimental Profile0 (WanGP9905) changes model placement for Profiles 1 and 3 too; profile numbers and saved settings are preserved. Fish Audio is unsupported on this runtime.
        </p>}
        {systemConfig.saved_runtime === 'wangp9905' && !profile0Allowed && <p className="text-[10px] text-text-muted">
          Profile 0 is unavailable: {systemConfig.profile0_capability_reason ?? 'select VMM and provide the pinned native allocator first'}.
        </p>}

        <SelectField
          label="Video Profile"
          value={String(systemConfig.video_profile)}
          options={profileOptions}
          onChange={val => updateConfigWithAutoFlip({ video_profile: parseFloat(val) })}
        />

        <SelectField
          label="Image Profile"
          value={String(systemConfig.image_profile)}
          options={profileOptions}
          onChange={val => updateConfigWithAutoFlip({ image_profile: parseFloat(val) })}
        />

        <SelectField
          label="Audio Profile"
          value={String(systemConfig.audio_profile)}
          options={profileOptions}
          onChange={val => updateConfigWithAutoFlip({ audio_profile: parseFloat(val) })}
        />

        <p className="text-[10px] text-text-muted">
          Profile changes take effect on next model load
        </p>

        {/* VRAM Safety Coefficient */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-[11px] text-text-muted uppercase tracking-wider">VRAM Safety Coefficient</label>
            <span className="text-xs text-text-secondary">{(systemConfig.vram_safety_coefficient ?? 0.8).toFixed(2)}</span>
          </div>
          <input
            type="range" min={0.5} max={0.95} step={0.05}
            value={systemConfig.vram_safety_coefficient ?? 0.8}
            onChange={e => updateConfigWithAutoFlip({ vram_safety_coefficient: parseFloat(e.target.value) })}
            className="w-full"
          />
          <div className="flex justify-between text-[8px] text-text-muted mt-0.5 px-0.5">
            <span>0.50 (conservative)</span>
            <span>0.80 (default)</span>
            <span>0.95 (aggressive)</span>
          </div>
          <p className="text-[10px] text-text-muted mt-1">
            {(() => {
              // Use detected VRAM when available so the math is honest.
              // Falls back to 24 GB if detection hasn't completed yet
              // — the auto card populates the store on mount.
              const totalVram = systemDetect?.hardware?.gpu_vram_gb ?? 24
              const coef = systemConfig.vram_safety_coefficient ?? 0.8
              return `Max VRAM target: ~${(totalVram * coef).toFixed(1)} GB of ${totalVram} GB.`
            })()} Lower = more headroom for spikes (long videos, VAE decode). Takes effect on next model load.
          </p>
        </div>
        <label className="flex items-center gap-2 text-xs text-text-secondary">
          <input
            type="checkbox"
            checked={systemConfig.keep_loras_loaded === true}
            onChange={event => updateConfig({ keep_loras_loaded: event.target.checked })}
            className="accent-[var(--accent)]"
          />
          Reuse unchanged LoRAs when RAM permits
        </label>
      </div>
    </>
  )

  return (
    <div className="space-y-5">
      <ThemeSection />

      <hr className="border-border" />

      {/* Storage Manager — usage analytics + duplicate reclaim */}
      <button
        onClick={() => useStore.getState().setStorageDashboardOpen(true)}
        className="flex items-center gap-2 w-full px-3 py-2 rounded-lg border border-border text-xs text-text-secondary hover:text-text-primary hover:border-border-light transition-colors"
      >
        <HardDrive size={13} className="text-accent-blue" />
        <span className="flex-1 text-left">Storage Manager</span>
        <span className="text-[10px] text-text-muted">usage, duplicates, cleanup</span>
      </button>

      <hr className="border-border" />

      {/* Model Visibility — moved to top */}
      <ModelVisibilitySection />

      <hr className="border-border" />

      {/* Linked model folders — reuse checkpoints from other installs */}
      <LinkedModelFoldersSection />

      <hr className="border-border" />

      <ComfyUISettingsPanel />

      <hr className="border-border" />

      {/* Auto-tune card always visible. The fields below are
          conditionally hidden based on autoOn. */}
      <AutoPerformanceCard />

      <GenerationPreviewSetting />
      <MemorySettingsPanel />

      {/* Auto ON: collapse the advanced fields under an expander.
          The expander defaults closed — power users who want to peek
          at what auto picked can open it without leaving the page. */}
      {autoOn ? (
        <div>
          <button
            onClick={() => setAdvancedOpen(o => !o)}
            className="flex items-center gap-1 text-[11px] text-text-muted hover:text-text-secondary transition-colors"
          >
            {advancedOpen ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
            {advancedOpen ? 'Hide' : 'Show'} advanced settings
          </button>
          {advancedOpen && (
            <div className="mt-4 space-y-5 pl-2 border-l-2 border-border/30">
              {renderAdvancedFields()}
            </div>
          )}
        </div>
      ) : (
        // Auto OFF: show fields directly + a "Reset to auto-tune"
        // affordance below them. The Reset button just toggles auto
        // back ON, which triggers the apply endpoint via the card.
        <>
          {renderAdvancedFields()}
        </>
      )}

      <hr className="border-border" />

      {/* Output Codecs */}
      <div className="space-y-4">
        <h3 className="text-[11px] text-text-secondary uppercase tracking-wider font-medium">Output Codecs</h3>

        <SelectField
          label="Video Codec"
          value={systemConfig.video_output_codec}
          options={videoCodecOptions}
          onChange={val => updateConfig({ video_output_codec: val })}
        />

        <label className="flex items-center gap-2 text-xs text-text-secondary">
          <input
            type="checkbox"
            checked={systemConfig.background_video_save === true}
            onChange={event => updateConfig({ background_video_save: event.target.checked })}
            className="accent-[var(--accent)]"
          />
          Save single-window H3 Frames videos in the background (experimental)
        </label>

        <SelectField
          label="Image Codec"
          value={systemConfig.image_output_codec}
          options={imageCodecOptions}
          onChange={val => updateConfig({ image_output_codec: val })}
        />
      </div>
    </div>
  )
}

export function GenerationPreviewSetting() {
  const systemConfig = useStore(s => s.systemConfig)
  const updateConfig = useStore(s => s.updateSystemConfig)
  const modelType = useStore(s => s.params.model_type)
  const models = useStore(s => s.models)
  const generationMode = useStore(s => s.generationMode)

  if (!systemConfig) return null

  const model = models.find(candidate => candidate.model_type === modelType)
  const support = model?.preview_support
  const isVisualGenerationMode = generationMode !== 'audio' && generationMode !== 'tools'
  const supportRows: { key: keyof GenerationPreviewSupport; label: string }[] = [
    { key: 'rgb', label: 'Fast Frames' },
    { key: 'tiny_vae_frames', label: 'Clearer Frames (Tiny VAE)' },
    { key: 'tiny_vae_video', label: 'Live Video (Tiny VAE)' },
  ]
  const description = generationMode === 'audio'
    ? 'Audio generation has no visual previews. This global preference applies to your next image or video generation.'
    : generationMode === 'tools'
      ? 'Tools mode does not use visual previews. This global preference applies to your next image or video generation.'
      : 'Previews are approximate and may be silent; they add GPU work and time. Takes effect on the next generation.'

  return (
    <section className="space-y-2">
      <label htmlFor="generation-preview-mode" className="text-[11px] text-text-muted uppercase tracking-wider block">
        Generation Preview
      </label>
      <select
        id="generation-preview-mode"
        aria-describedby={`generation-preview-details generation-preview-description${generationMode === 'image' ? ' generation-preview-image-description' : ''}`}
        value={systemConfig.generation_preview ?? 'tiny_vae_video'}
        onChange={event => updateConfig({generation_preview: event.target.value as GenerationPreviewMode})}
        className="w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
      >
        <option value="off">Off</option>
        <option value="rgb">Fast Frames</option>
        <option value="tiny_vae_frames">Clearer Frames (Tiny VAE)</option>
        <option value="tiny_vae_video">Live Video (Tiny VAE)</option>
      </select>
      <div id="generation-preview-details" className="space-y-1 text-[10px] text-text-muted">
        <p className="min-w-0 break-words [overflow-wrap:anywhere]" style={{minWidth: 0, overflowWrap: 'anywhere'}}>
          {model
            ? <>Studio model: <span className="text-text-secondary">{model.name}</span></>
            : modelType
              ? <>Selected Studio model is unavailable ({modelType}).</>
              : 'No Studio model selected.'}
        </p>
        {isVisualGenerationMode ? (
          <>
            <div role="group" aria-label="Preview support" className="space-y-1">
              {supportRows.map(({key, label}) => {
                const supported = support?.[key]
                const status = typeof supported !== 'boolean'
                  ? 'Unknown'
                  : supported
                    ? generationMode === 'image' && key === 'tiny_vae_video'
                      ? 'Supported · still previews'
                      : 'Supported'
                    : 'Unavailable'
                return (
                  <div
                    key={key}
                    data-preview-capability={key}
                    className="flex items-start justify-between gap-2"
                  >
                    <span className="min-w-0 break-words [overflow-wrap:anywhere]" style={{minWidth: 0, overflowWrap: 'anywhere'}}>{label}</span>
                    <span data-preview-capability-status className="shrink-0 text-text-secondary">{status}</span>
                  </div>
                )
              })}
            </div>
            {!model
              ? <p>Choose a Studio model to check preview support.</p>
              : supportRows.some(({key}) => typeof support?.[key] !== 'boolean')
                ? <p>Preview support hasn't been reported for this model.</p>
                : null}
          </>
        ) : null}
      </div>
      <p id="generation-preview-description" className="text-[10px] text-text-muted">{description}</p>
      {generationMode === 'image' && (
        <p id="generation-preview-image-description" className="text-[10px] text-text-muted">
          Image generations show still previews, including when Live Video is selected.
        </p>
      )}
    </section>
  )
}
