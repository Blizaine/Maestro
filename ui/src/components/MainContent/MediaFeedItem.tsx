import { outputIdentity } from '../../lib/galleryIdentity'
import { directorGalleryGroupKey } from '../../lib/directorGalleryGroups'
import { useState, useRef, useEffect, useLayoutEffect, useCallback, type CSSProperties } from 'react'
import { createPortal } from 'react-dom'
import { Pencil, RefreshCw, Copy, Trash2, Check, Combine, Loader2, Heart, ArrowLeftToLine, Download, FolderInput, Scissors, FastForward, BookMarked, Info, ChevronDown, ChevronUp, MoreHorizontal, ScanFace, Maximize2, Columns2, WandSparkles } from 'lucide-react'
import { SaveRecipeDialog } from '../Recipes/SaveRecipeDialog'
import { FaceRefinerDialog } from '../Characters/FaceRefiner'
import { MediaTrimDialog } from '../shared/MediaTrimDialog'
import { useStore } from '../../stores/useStore'
import { readStudioImageEditReceipt, useStudioImageEdit } from '../../stores/useStudioImageEdit'
import { isKreaIdentityEdit, normalizeKreaIdentitySettings } from '../../lib/kreaIdentityControls'
import { getUploadUrl, fetchOutputMetadata, getFileUrl, moveOutput, uploadImage } from '../../api/client'
import { requestOpenComfyUIWorkflow, type ComfyUIScalar } from '../../api/comfyui'
import type { EditorAsset, OutputFile, OutputMetadata } from '../../types'
import { formatGenerationDuration } from '../../lib/format'
import { formatDuration } from '../../lib/durationPlanning'
import { modelDisplayName } from '../../lib/modelDisplay'
import { sendToGalleryInput, useGalleryInputs, type GalleryInputTarget } from '../../lib/galleryInputs'
import { getVideoPosterUrl } from '../../lib/thumbnailCache'
import { useVideoPosterSize } from '../../lib/useVideoPosterSize'
import { getGalleryVideoIdentity, useGalleryVideoFrameAspect } from '../../lib/galleryVideoFit'
import { useMediaDuration } from '../../lib/mediaDuration'
import { getMediaTimestamp } from '../../lib/mediaTimestamp'
import { MediaMetadataDetails } from './MediaMetadataDetails'
import { MediaDurationBadge } from './MediaDurationBadge'
import { GalleryAudioPlayer } from './GalleryAudioPlayer'

interface Props {
  file: OutputFile
  index: number
  isActive: boolean
  onActivate: (index: number) => void
  onPlaybackStart: (index: number, media: HTMLMediaElement) => void
  onMeasured: (index: number, height: number) => void
  onOpenViewer?: (file: OutputFile, options?: { compare?: boolean; currentTime?: number }) => void
  style?: CSSProperties
}

/** Image component that retries loading if the file isn't fully written yet.
 *
 * Backstops the backend's atomic image-write guarantee in two ways:
 *   1. onError — fires when the request fails outright (404 during the
 *      tiny window between job-complete signal and file existence).
 *   2. onLoad with naturalWidth === 0 — fires when the backend returned
 *      bytes the browser couldn't decode (truncated/corrupt body that
 *      still produced a 200 OK with matching Content-Length). The
 *      browser silently shows an empty box in this case; without the
 *      check the user sees a half-image and feels they need to refresh
 *      the page (which loses Studio prompts/settings/reference images).
 */
function RetryImage({ url, alt }: { url: string; alt: string }) {
  const [src, setSrc] = useState(url)
  const retries = useRef(0)
  const maxRetries = 5

  const scheduleRetry = useCallback(() => {
    if (retries.current < maxRetries) {
      retries.current++
      setTimeout(() => {
        setSrc(`${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`)
      }, 800 * retries.current)
    }
  }, [url])

  const handleError = useCallback(() => {
    scheduleRetry()
  }, [scheduleRetry])

  const handleLoad = useCallback((e: React.SyntheticEvent<HTMLImageElement>) => {
    // Truncated body that decoded to nothing — browser fired onLoad
    // (Content-Length matched) but produced a 0×0 image. Treat as
    // failure and retry with a cache-busted URL.
    const img = e.currentTarget
    if (img.naturalWidth === 0 || img.naturalHeight === 0) {
      scheduleRetry()
    }
  }, [scheduleRetry])

  return (
    <img
      key={src}
      src={src}
      alt={alt}
      className="w-full h-full object-contain"
      onError={handleError}
      onLoad={handleLoad}
    />
  )
}

export function MediaFeedItem({ file, index, isActive, onActivate, onPlaybackStart, onMeasured, onOpenViewer, style }: Props) {
  const browsingAllFolders = useStore(s => s.browsingAllFolders)
  const switchWorkspace = useStore(s => s.switchWorkspace)
  const setSelectedOutput = useStore(s => s.setSelectedOutput)
  const loadSettingsFromOutput = useStore(s => s.loadSettingsFromOutput)
  const rerollGeneration = useStore(s => s.rerollGeneration)
  const deleteOutput = useStore(s => s.deleteSelectedOutput)
  const rejoinClipGroup = useStore(s => s.rejoinClipGroup)
  const rejoinPipelineClips = useStore(s => s.rejoinPipelineClips)
  const setDirectorGalleryGroupExpanded = useStore(s => s.setDirectorGalleryGroupExpanded)
  const loadSavedPipeline = useStore(s => s.loadSavedPipeline)
  const setDashboardOpen = useStore(s => s.setDashboardOpen)
  const removeOutputFromGallery = useStore(s => s.removeOutputFromGallery)
  const toggleFavorite = useStore(s => s.toggleFavorite)
  const setContinueVideo = useStore(s => s.setContinueVideo)
  const setStudioVideoWorkflow = useStore(s => s.setStudioVideoWorkflow)
  const setSidebarMode = useStore(s => s.setSidebarMode)
  const setSidebarOpen = useStore(s => s.setSidebarOpen)
  const openRetakeDialog = useStore(s => s.openRetakeDialog)
  const inputTargets = useGalleryInputs(s => s.targets)
  const receivingGalleryInput = useGalleryInputs(s => s.receiving)
  const workspaces = useStore(s => s.workspaces)
  const activeWorkspace = useStore(s => s.activeWorkspace)
  const directorGroup = file.director_group
  const directorGroupState = useStore(s => directorGroup
    ? s.directorGalleryGroups[directorGalleryGroupKey(file.workspace || s.activeWorkspace, directorGroup.pipeline_id)]
    : undefined)
  const isDirectorChild = file.type === 'video'
    && !!file.director_pipeline_id
    && file.director_clip_index != null
  // Uploads stay outside workspace move/favorite actions. Their dedicated
  // delete endpoint is safe for this virtual folder.
  const browsingUploads = useStore(s => s.browsingUploads)
  // Used to translate the raw model_type slug (e.g.
  // "ltx2_22B_distilled_1_1") in the per-clip metadata bar into the
  // human-readable display name (e.g. "LTX-2.3 Distilled 1.1 22B")
  // via modelDisplayName().
  const models = useStore(s => s.models)

  const saveRecipeFromOutput = useStore(s => s.saveRecipeFromOutput)
  const nsfwMode = useStore(s => !!s.servicesConfig?.nsfw_mode)

  const fileIdentity = getGalleryVideoIdentity(file)
  const [metaEntry, setMetaEntry] = useState<{ identity: string; value: OutputMetadata } | null>(null)
  const [metaLoadedIdentity, setMetaLoadedIdentity] = useState<string | null>(null)
  const meta = metaEntry?.identity === fileIdentity ? metaEntry.value : null
  const metaLoaded = metaLoadedIdentity === fileIdentity
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [deleteError, setDeleteError] = useState('')
  const [deleting, setDeleting] = useState(false)
  const [showSaveRecipe, setShowSaveRecipe] = useState(false)
  const [showFaceRefiner, setShowFaceRefiner] = useState(false)
  const confirmRef = useRef(false)
  const deletingRef = useRef(false)
  const timeoutRef = useRef<ReturnType<typeof setTimeout>>(undefined)
  const [copied, setCopied] = useState(false)
  const [copiedOriginalPrompt, setCopiedOriginalPrompt] = useState(false)
  const [rejoining, setRejoining] = useState(false)
  const [directorGroupAction, setDirectorGroupAction] = useState<'edit' | 'rejoin' | null>(null)
  const [directorGroupFeedback, setDirectorGroupFeedback] = useState('')
  const [childRejoinError, setChildRejoinError] = useState('')
  const [sentToInput, setSentToInput] = useState('')
  const sentToInputTimer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const [sendingToInput, setSendingToInput] = useState('')
  const [inputError, setInputError] = useState('')
  const [trimInput, setTrimInput] = useState<{ target: GalleryInputTarget; source: EditorAsset } | null>(null)
  const [showActionMenu, setShowActionMenu] = useState(false)
  const [showMoveMenu, setShowMoveMenu] = useState(false)
  const [showDetails, setShowDetails] = useState(false)
  const [moving, setMoving] = useState(false)
  const actionMenuRef = useRef<HTMLDivElement>(null)
  const actionMenuButtonRef = useRef<HTMLButtonElement>(null)
  const actionMenuPopupRef = useRef<HTMLDivElement>(null)
  const itemRef = useRef<HTMLDivElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const currentFileIdentityRef = useRef(fileIdentity)
  useLayoutEffect(() => {
    currentFileIdentityRef.current = fileIdentity
  }, [fileIdentity])
  const videoFit = useGalleryVideoFrameAspect(fileIdentity, meta?.media_info, file.size, videoRef)
  const posterSize = useVideoPosterSize(videoRef, file.type === 'video' ? fileIdentity : '')
  const measuredMediaInfo = meta?.media_info
  const durationSeed = measuredMediaInfo?.size_bytes === file.size
    ? measuredMediaInfo.duration_seconds
    : undefined
  const mediaDuration = useMediaDuration(itemRef, file, durationSeed)
  const audioRef = useRef<HTMLAudioElement>(null)

  useEffect(() => () => {
    clearTimeout(sentToInputTimer.current)
    clearTimeout(timeoutRef.current)
  }, [])

  // Measure actual height and report to parent
  useEffect(() => {
    const el = itemRef.current
    if (!el) return
    const ro = new ResizeObserver((entries) => {
      const height = entries[0].borderBoxSize?.[0]?.blockSize ?? entries[0].contentRect.height
      onMeasured(index, height)
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [index, onMeasured])

  // Lazy load metadata when first visible
  useEffect(() => {
    if (metaLoaded) return
    const el = itemRef.current
    if (!el) return
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting && currentFileIdentityRef.current === fileIdentity) {
          observer.disconnect()
          setMetaLoadedIdentity(fileIdentity)
          fetchOutputMetadata(file.name, file.workspace)
            .then(value => {
              if (currentFileIdentityRef.current === fileIdentity) {
                setMetaEntry({ identity: fileIdentity, value })
              }
            })
            .catch(() => {})
        }
      },
      { threshold: 0.1 }
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [file.name, file.workspace, fileIdentity, metaLoaded])

  // Multi-window media becomes gallery-visible before its final sidecar is
  // necessarily written.  The first request can therefore return embedded
  // runtime metadata whose `prompt` is the compiled per-window payload. Once
  // the output listing reports the sidecar, replace that transient view with
  // the authoritative source prompt, plan, and timing metadata.
  useEffect(() => {
    if (!metaLoaded || !file.metadata_ready || !meta || meta.source === 'sidecar') return
    let cancelled = false
    fetchOutputMetadata(file.name, file.workspace)
      .then(nextMeta => {
        if (!cancelled) setMetaEntry({ identity: fileIdentity, value: nextMeta })
      })
      .catch(() => {})
    return () => { cancelled = true }
  }, [file.name, file.workspace, file.metadata_ready, file.metadata_updated_at, fileIdentity, metaLoaded, meta])

  // Pause video when scrolled out of view (but don't auto-play when scrolled in)
  useEffect(() => {
    if (!videoRef.current) return
    if (!isActive) {
      videoRef.current.pause()
    }
  }, [isActive])

  const params = meta?.params as Record<string, unknown> | null
  const comfyWorkflowId = params?.generation_engine === 'comfyui' && typeof params.comfyui_workflow_id === 'string'
    ? params.comfyui_workflow_id
    : null
  const comfyInputs = (() => {
    const value = params?.comfyui_inputs
    if (!value || typeof value !== 'object' || Array.isArray(value)) return {}
    return Object.fromEntries(Object.entries(value).filter(([, item]) =>
      typeof item === 'string' || typeof item === 'boolean' || (typeof item === 'number' && Number.isFinite(item)),
    )) as Record<string, ComfyUIScalar>
  })()
  const uploadFilenames = meta?.upload_filenames as Record<string, string | string[]> | undefined
  const mediaTimestamp = getMediaTimestamp(meta?.timestamp, file.created_at)

  const h3WindowPlan = (
    params?.h3_window_plan && typeof params.h3_window_plan === 'object'
      ? params.h3_window_plan as Record<string, unknown>
      : null
  )
  const ltxWindowPlan = (
    params?.ltx_window_plan && typeof params.ltx_window_plan === 'object'
      ? params.ltx_window_plan as Record<string, unknown>
      : null
  )
  const effectiveWindowPrompts = (() => {
    for (const direct of [params?.h3_window_prompts, params?.ltx_window_prompts]) {
      if (Array.isArray(direct)) {
        const prompts = direct.map(value => String(value || '').trim()).filter(Boolean)
        if (prompts.length > 0) return prompts
      }
    }
    for (const planned of [h3WindowPlan?.window_prompts, ltxWindowPlan?.window_prompts]) {
      if (Array.isArray(planned)) {
        const prompts = planned.map(value => String(value || '').trim()).filter(Boolean)
        if (prompts.length > 0) return prompts
      }
    }
    return []
  })()
  const effectivePromptPlan = h3WindowPlan || ltxWindowPlan
  const enhancement = params?._prompt_enhancement as Record<string, unknown> | undefined
  const rawPrompt = String(
    params?._tts_original_prompt
      || params?.prompt
      || '',
  )
  const immutableWindowSourcePrompt = String(
    effectivePromptPlan?.source_prompt
      || params?._h3_original_prompt
      || params?._ltx_original_prompt
      || enhancement?.original_prompt
      || rawPrompt,
  )
  // Never label a compiled H3/LTX window payload as the source prompt. The
  // planner's immutable source is authoritative even while only embedded
  // in-progress metadata is available.
  const prompt = effectiveWindowPrompts.length > 0
    ? immutableWindowSourcePrompt
    : rawPrompt
  const originalPrompt = effectiveWindowPrompts.length > 0
    ? ''
    : String(params?._h3_original_prompt || params?._ltx_original_prompt || enhancement?.original_prompt || '')
  const effectivePromptPlannedBy = String(
    effectivePromptPlan?.planned_by || '',
  ).trim().toLowerCase()
  const effectivePromptMode = String(
    params?.minimax_h3_sequence_prompt_mode
      || params?.ltx_window_prompt_mode
      || '',
  ).trim().toLowerCase()
  const generatedWindowPrompts = (
    effectiveWindowPrompts.length > 0
    && effectivePromptPlannedBy !== 'manual'
    && effectivePromptMode !== 'manual'
  )
  const cardPrompt = effectiveWindowPrompts[0] || prompt
  const windowPromptsHeading = generatedWindowPrompts
    ? 'Generated window prompts'
    : 'Effective window prompts'
  const h3PlanningWarnings = Array.isArray(h3WindowPlan?.planning_warnings)
    ? h3WindowPlan.planning_warnings.map(value => String(value || '').trim()).filter(Boolean)
    : []
  const h3PlanningDiagnostics = Array.isArray(h3WindowPlan?.planning_diagnostics)
    ? h3WindowPlan.planning_diagnostics.map(value => String(value || '').trim()).filter(Boolean)
    : []
  const h3PlanningNotes = Array.isArray(h3WindowPlan?.planning_notes)
    ? h3WindowPlan.planning_notes.map(value => String(value || '').trim()).filter(Boolean)
    : []
  const modelType = (params?.model_type as string) || ''
  const modelLabel = modelDisplayName(modelType, models)
  const isAudio = file.type === 'audio'
  const actualResolution = !isAudio && meta?.media_info?.width && meta.media_info.height
    ? `${meta.media_info.width} × ${meta.media_info.height}`
    : ''
  const resolution = isAudio ? '' : (actualResolution || (params?.resolution as string) || '')
  const seed = params?.seed as number | undefined
  const generationTime = meta?.generation_time
  const inferenceSteps = params?.num_inference_steps as number | undefined
  const guidanceScale = params?.guidance_scale as number | undefined
  const kreaIdentity = isKreaIdentityEdit(modelType)
    && params?.custom_settings && typeof params.custom_settings === 'object'
    && 'krea2_ref_boost' in params.custom_settings
      ? normalizeKreaIdentitySettings(params.custom_settings) : null
  const kreaReferenceCount = (Array.isArray(params?.image_refs) ? params.image_refs.length : 0)
    + (Number(params?.image_mode) === 2 && (params?.image_start || params?.image_guide || params?.video_guide) ? 1 : 0)
  const activeLoras = (() => {
    const value = params?.activated_loras
    if (Array.isArray(value)) return value.map(item => String(item)).filter(Boolean)
    return typeof value === 'string' && value ? [value] : []
  })()
  const loraWeights = (() => {
    const value = params?.loras_multipliers
    if (Array.isArray(value)) return value.map(item => String(item))
    if (typeof value === 'string' && value) return value.split(/[;,]/).map(item => item.trim())
    return []
  })()
  const turboEnabled = params?.minimax_h3_turbo_mode === true
  const turboPreset = String(params?.minimax_h3_turbo_preset || '')
  const pddEnabled = turboEnabled && (
    turboPreset.toLowerCase().includes('pdd')
    || activeLoras.some(item => item.toLowerCase().includes('pdd') || item.toLowerCase().includes('-acc-'))
  )
  const firstBlockEnabled = params?.skip_steps_cache_type === 'first_block'
  const solEnabled = String(params?.override_attention || '').toLowerCase() === 'sol'
  const slaEnabled = String(params?.override_attention || '').toLowerCase() === 'sla'
  const vedaEnabled = String(params?.override_attention || '').toLowerCase() === 'veda'
  const fusedFourStep = modelType.includes('fused_turbo')
  const h3Workflow = modelType.includes('minimax_h3')
    ? (modelType.includes('ref2va') ? 'Omni / Ref2VA' : 'First / Last / FL2VA')
    : ''
  const optimizationLabels = [
    ...(fusedFourStep ? ['Fused 4-Step'] : []),
    ...(turboEnabled ? ['Turbo'] : []),
    ...(pddEnabled ? ['PDD'] : []),
    ...(solEnabled ? ['Sol Engine'] : []),
    ...(slaEnabled ? ['SLA'] : []),
    ...(vedaEnabled ? ['Veda'] : []),
    ...(firstBlockEnabled ? ['First Block Cache'] : []),
  ]

  const timedWindowSeconds = Array.isArray(meta?.multi_window_timing?.window_generation_seconds)
    ? meta.multi_window_timing.window_generation_seconds
      .map(value => Number(value))
      .filter(value => Number.isFinite(value) && value >= 0)
    : []
  const numberValue = (value: unknown) => {
    const parsed = Number(value)
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 0
  }
  const windowCount = Math.max(
    1,
    Math.round(numberValue(meta?.multi_window_timing?.window_count)),
    Math.round(numberValue(h3WindowPlan?.window_count)),
    Math.round(numberValue(ltxWindowPlan?.window_count)),
    effectiveWindowPrompts.length,
  )
  const isMultiWindow = windowCount > 1
  const explicitSceneDuration = numberValue(meta?.multi_window_timing?.scene_duration_seconds)
    || numberValue(params?.duration_seconds)
    || numberValue(params?.audio_duration_seconds)
  const frameCount = numberValue(params?.video_length)
  const explicitFps = numberValue(params?.fps)
  const inferredFps = explicitFps || (
    modelType.includes('ltx') ? 25 : modelType.includes('minimax_h3') ? 24 : 0
  )
  const frameSceneDuration = (
    frameCount > 0 && inferredFps > 0 ? frameCount / inferredFps : 0
  )
  const sceneDurationSeconds = (
    file.type === 'video' ? frameSceneDuration : explicitSceneDuration
  ) || explicitSceneDuration || frameSceneDuration
  const totalWindowGenerationSeconds = numberValue(
    meta?.multi_window_timing?.total_generation_seconds,
  ) || (isMultiWindow ? numberValue(generationTime) : 0)
  const singleWindowGenerationSeconds = !isMultiWindow
    ? (
      numberValue(generationTime)
      || numberValue(meta?.multi_window_timing?.total_generation_seconds)
      || numberValue(timedWindowSeconds[0])
    )
    : 0
  const completedWindowCount = Math.min(
    windowCount,
    Math.max(
      timedWindowSeconds.length,
      Math.round(numberValue(meta?.multi_window_timing?.completed_windows)),
    ),
  )

  const multiClipInfo = params?.multi_clip_info as { group_id: string; index: number; total: number } | undefined
  const groupId = multiClipInfo?.group_id
  const clipIndex = multiClipInfo?.index
  const clipTotal = multiClipInfo?.total

  const rawStart = uploadFilenames?.image_start
  const rawEnd = uploadFilenames?.image_end
  const imageStartFile = Array.isArray(rawStart) ? (rawStart.find((f: string) => f) || null) : rawStart
  const imageEndFile = Array.isArray(rawEnd) ? (rawEnd.find((f: string) => f) || null) : rawEnd

  const handleSelect = useCallback(() => {
    onActivate(index)
  }, [index, onActivate])

  const handlePlaybackStart = useCallback((event: React.SyntheticEvent<HTMLMediaElement>) => {
    // A direct Play action is the strongest possible selection signal. Unmute
    // immediately (before React's active-card rerender) so native controls and
    // fullscreen playback both begin with sound.
    event.currentTarget.muted = false
    onPlaybackStart(index, event.currentTarget)
  }, [index, onPlaybackStart])

  const handleLoadSettings = useCallback(() => {
    if (comfyWorkflowId) {
      requestOpenComfyUIWorkflow(comfyWorkflowId, comfyInputs)
      return
    }
    setSelectedOutput(index)
    setTimeout(() => loadSettingsFromOutput(), 50)
  }, [comfyWorkflowId, comfyInputs, index, setSelectedOutput, loadSettingsFromOutput])

  const handleReroll = useCallback(() => {
    setSelectedOutput(index)
    setTimeout(() => rerollGeneration(), 50)
  }, [index, setSelectedOutput, rerollGeneration])

  const copyPromptText = (
    text: string,
    setCopyState: (copied: boolean) => void,
  ) => {
    if (!text) return
    const markCopied = () => {
      setCopyState(true)
      setTimeout(() => setCopyState(false), 1500)
    }
    const fallbackCopy = () => {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      document.body.removeChild(ta)
      markCopied()
    }
    // navigator.clipboard requires secure context; fallback to execCommand
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(fallbackCopy)
    } else {
      fallbackCopy()
    }
  }

  const handleCopyPrompt = () => copyPromptText(prompt, setCopied)
  const handleCopyOriginalPrompt = () => copyPromptText(
    originalPrompt,
    setCopiedOriginalPrompt,
  )

  const handleDelete = async () => {
    if (deletingRef.current) return
    if (!confirmRef.current) {
      confirmRef.current = true
      setConfirmDelete(true)
      setDeleteError('')
      clearTimeout(timeoutRef.current)
      timeoutRef.current = setTimeout(() => {
        confirmRef.current = false
        setConfirmDelete(false)
      }, 3000)
      return
    }
    clearTimeout(timeoutRef.current)
    confirmRef.current = false
    setConfirmDelete(false)
    setDeleteError('')
    deletingRef.current = true
    setDeleting(true)

    // Releasing the browser media request can let Windows remove an unlocked
    // file. If deletion fails, restore the same URL, playhead and play state.
    const media = videoRef.current || audioRef.current
    const playback = media ? {
      element: media,
      source: media.getAttribute('src') || file.url,
      currentTime: media.currentTime,
      wasPlaying: !media.paused,
    } : null
    const restorePlayback = () => {
      if (!playback || !playback.element.isConnected) return
      const element = playback.element
      const restore = () => {
        element.removeEventListener('loadedmetadata', restore)
        try { element.currentTime = playback.currentTime } catch { /* seek may be unavailable */ }
        if (playback.wasPlaying) void element.play().catch(() => {})
      }
      element.addEventListener('loadedmetadata', restore, { once: true })
      element.setAttribute('src', playback.source)
      element.load()
      if (element.readyState >= 1) restore()
    }
    if (media) {
      media.pause()
      media.removeAttribute('src')
      media.load()
    }
    setSelectedOutput(index)
    try {
      const result = await deleteOutput(file)
      if (!result.ok) {
        restorePlayback()
        setDeleteError(result.error || `Could not delete ${browsingUploads ? 'upload' : 'output'}.`)
        return
      }
      setShowActionMenu(false)
    } catch (error) {
      // Store actions return failures, but keep the component resilient if
      // another caller implementation rejects in the future.
      restorePlayback()
      setDeleteError(error instanceof Error ? error.message : String(error))
    } finally {
      deletingRef.current = false
      setDeleting(false)
    }
  }

  const handleRejoin = async (): Promise<boolean> => {
    if (!groupId && !file.director_pipeline_id) return false
    setRejoining(true)
    setChildRejoinError('')
    try {
      if (file.director_pipeline_id) {
        await rejoinPipelineClips(file.director_pipeline_id)
      } else if (groupId) {
        await rejoinClipGroup(groupId, file.workspace)
      }
      return true
    } catch (error) {
      setChildRejoinError(error instanceof Error ? error.message : String(error))
      return false
    } finally {
      setRejoining(false)
    }
  }

  const handleEditDirectorShots = async () => {
    if (!directorGroup) return
    setDirectorGroupAction('edit')
    setDirectorGroupFeedback('Loading saved Director shots…')
    try {
      await loadSavedPipeline(directorGroup.pipeline_id)
      const selected = useStore.getState().dashboardSelectedPipeline
      if (selected?.pipeline_id !== directorGroup.pipeline_id) {
        throw new Error('Could not load the saved Director project.')
      }
      setDashboardOpen(true)
      setDirectorGroupFeedback('Saved Director shots opened in the Dashboard.')
    } catch (error) {
      setDirectorGroupFeedback(error instanceof Error ? error.message : String(error))
    } finally {
      setDirectorGroupAction(null)
    }
  }

  const handleRejoinDirectorGroup = async () => {
    if (!directorGroup) return
    setDirectorGroupAction('rejoin')
    setDirectorGroupFeedback('Rejoining current Director shots…')
    try {
      await rejoinPipelineClips(directorGroup.pipeline_id)
      setDirectorGroupFeedback('A new joined video was created from the current shots.')
    } catch (error) {
      setDirectorGroupFeedback(error instanceof Error ? error.message : String(error))
    } finally {
      setDirectorGroupAction(null)
    }
  }

  // Render outside the scrolling feed: an upward-opening menu on the first
  // card otherwise gets clipped by the gallery toolbar, regardless of z-index.
  useLayoutEffect(() => {
    if (!showActionMenu) return
    const menu = actionMenuPopupRef.current
    const anchor = actionMenuButtonRef.current
    if (!menu || !anchor) return
    const viewport = window.visualViewport
    const place = () => {
      const padding = 12, gap = 8
      const left = (viewport?.offsetLeft ?? 0) + padding
      const top = (viewport?.offsetTop ?? 0) + padding
      const width = Math.max(1, (viewport?.width ?? window.innerWidth) - padding * 2)
      const bottom = top + Math.max(1, (viewport?.height ?? window.innerHeight) - padding * 2)
      const rect = anchor.getBoundingClientRect()
      const above = Math.max(0, Math.min(rect.top - gap, bottom) - top)
      const below = Math.max(0, bottom - Math.max(rect.bottom + gap, top))
      const opensDown = below > above
      const menuWidth = Math.min(256, width)
      menu.style.width = `${menuWidth}px`
      menu.style.maxHeight = `${Math.min(420, Math.max(above, below))}px`
      const height = menu.getBoundingClientRect().height
      menu.style.left = `${Math.max(left, Math.min(rect.right - menuWidth, left + width - menuWidth))}px`
      menu.style.top = `${Math.max(top, Math.min(opensDown ? rect.bottom + gap : rect.top - gap - height, bottom - height))}px`
    }
    place()
    menu.focus({ preventScroll: true })
    const observer = new ResizeObserver(place)
    observer.observe(menu)
    const onScroll = (event: Event) => {
      // Scrolling the choices must not move their container or the gallery.
      if (event.target instanceof Node && menu.contains(event.target)) return
      place()
    }
    window.addEventListener('scroll', onScroll, true)
    window.addEventListener('resize', place)
    viewport?.addEventListener('resize', place)
    viewport?.addEventListener('scroll', place)
    return () => {
      observer.disconnect()
      window.removeEventListener('scroll', onScroll, true)
      window.removeEventListener('resize', place)
      viewport?.removeEventListener('resize', place)
      viewport?.removeEventListener('scroll', place)
    }
  }, [showActionMenu])

  // The trigger and portaled menu share an outside-click boundary; workspace
  // choices stay within the same scrollable menu.
  useEffect(() => {
    if (!showActionMenu) return
    const handler = (e: PointerEvent) => {
      if (!actionMenuRef.current?.contains(e.target as Node)
        && !actionMenuPopupRef.current?.contains(e.target as Node)) {
        setShowActionMenu(false)
        setShowMoveMenu(false)
      }
    }
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowActionMenu(false)
        setShowMoveMenu(false)
        actionMenuButtonRef.current?.focus({ preventScroll: true })
      }
    }
    document.addEventListener('pointerdown', handler)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', handler)
      document.removeEventListener('keydown', escape)
    }
  }, [showActionMenu])

  const handleMove = async (targetWs: string) => {
    setMoving(true)
    setShowMoveMenu(false)
    try {
      await moveOutput(file.name, targetWs, file.workspace)
      // Remove the output from both the raw page and any expanded Director cache.
      removeOutputFromGallery(file, index)
      setShowActionMenu(false)
    } catch (e) {
      console.error('Move failed:', e)
    } finally {
      setMoving(false)
    }
  }

  const acceptGalleryMedia = async (target: GalleryInputTarget, media: File) => {
    await sendToGalleryInput(target.id, media)
    clearTimeout(sentToInputTimer.current)
    setSentToInput(target.id)
    sentToInputTimer.current = setTimeout(() => setSentToInput(''), 2000)
    setSidebarOpen(true)
  }

  const handleSendToInput = async (target: GalleryInputTarget, captureFrame = false) => {
    if (sendingToInput) return
    if (!captureFrame && (file.type === 'audio' || file.type === 'video')) {
      const workspace = file.workspace || (browsingUploads ? '__uploads__' : activeWorkspace)
      const origin = workspace === '__uploads__' ? 'upload' : 'output'
      videoRef.current?.pause()
      audioRef.current?.pause()
      setInputError('')
      setShowActionMenu(false)
      setTrimInput({ target, source: {
        id: outputIdentity(file), name: file.name, type: file.type, origin, workspace,
        url: origin === 'upload' ? getUploadUrl(file.name) : getFileUrl(file.name, workspace),
        duration: 0, width: 0, height: 0, fps: 0, has_audio: true,
      } })
      return
    }
    setSendingToInput(target.id)
    setInputError('')
    try {
      let media: File
      if (captureFrame) {
        media = await captureCurrentFrame()
      } else {
        const res = await fetch(getFileUrl(file.name, file.workspace))
        if (!res.ok) throw new Error(`Could not read gallery media (${res.status}).`)
        const blob = await res.blob()
        media = new File([blob], file.name, {
          type: blob.type.startsWith(`${file.type}/`) ? blob.type : file.type === 'video' ? 'video/mp4' : 'image/png',
        })
      }
      await acceptGalleryMedia(target, media)
    } catch (e) {
      setInputError(e instanceof Error ? e.message : 'Could not send media to this input.')
    } finally {
      setSendingToInput('')
    }
  }

  // Send the displayed frame through the same image input as a gallery still.
  const captureCurrentFrame = async (): Promise<File> => {
    let temporaryVideo: HTMLVideoElement | null = null
    try {
      let video = videoRef.current
      if (!video || video.readyState < 2 || video.videoWidth === 0 || video.seeking) {
        // Load offscreen without disturbing playback. Preserve a pending seek
        // instead of silently substituting frame zero for the selected frame.
        const requestedTime = video?.currentTime || 0
        video = document.createElement('video')
        temporaryVideo = video
        video.muted = true
        video.playsInline = true
        await new Promise<void>((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error('Video frame loading timed out.')), 15000)
          video!.onloadeddata = () => { clearTimeout(timer); resolve() }
          video!.onerror = () => { clearTimeout(timer); reject(new Error('Could not load the video frame.')) }
          video!.src = getFileUrl(file.name, file.workspace)
        })
        if (requestedTime > 0) await new Promise<void>((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error('Video frame seeking timed out.')), 15000)
          video!.onseeked = () => { clearTimeout(timer); resolve() }
          video!.onerror = () => { clearTimeout(timer); reject(new Error('Could not seek to the selected frame.')) }
          video!.currentTime = requestedTime
        })
      }
      const frameTime = video.currentTime
      const canvas = document.createElement('canvas')
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      const ctx = canvas.getContext('2d')
      if (!ctx) throw new Error('canvas unavailable')
      ctx.drawImage(video, 0, 0)
      const blob: Blob = await new Promise((resolve, reject) =>
        canvas.toBlob(b => (b ? resolve(b) : reject(new Error('frame capture failed'))), 'image/png')
      )
      const stem = file.name.replace(/\.[^.]+$/, '')
      return new File([blob], `${stem}_t${frameTime.toFixed(2)}s.png`, { type: 'image/png' })
    } finally {
      if (temporaryVideo) {
        temporaryVideo.onloadeddata = null
        temporaryVideo.onseeked = null
        temporaryVideo.onerror = null
        temporaryVideo.removeAttribute('src')
        temporaryVideo.load()
      }
    }
  }

  const handleContinueFrom = async () => {
    if (file.type !== 'video') return
    let url = ''
    try {
      const res = await fetch(getFileUrl(file.name, file.workspace))
      if (!res.ok) throw new Error(`Could not read source video (${res.status})`)
      const blob = await res.blob()
      const videoFile = new File([blob], file.name, { type: blob.type || 'video/mp4' })
      url = URL.createObjectURL(videoFile)
      const video = document.createElement('video')
      video.preload = 'metadata'
      const duration = await new Promise<number>((resolve, reject) => {
        video.onloadedmetadata = () => resolve(
          video.duration && isFinite(video.duration) ? video.duration : 0,
        )
        video.onerror = () => reject(new Error('Could not read source video metadata'))
        video.src = url
        video.load()
      })
      const uploaded = await uploadImage(videoFile)

      // Route through the named Studio workflow, not only the legacy numeric
      // image_mode. The v2 sidecar renders from studioVideoWorkflow, so writing
      // image_mode alone left the UI in Frames even though the upload succeeded.
      // Switch first because the workflow transition restores/clears its own
      // isolated slate; attach the source afterward so that transition cannot
      // wipe the clip we just prepared.
      setSidebarMode('studio')
      setStudioVideoWorkflow('extend')
      setContinueVideo(videoFile, uploaded.path, url, duration)
      setSidebarOpen(true)
    } catch (e) {
      if (url) URL.revokeObjectURL(url)
      console.error('Failed to load video for continuation:', e)
    }
  }

  const handleDownloadFile = (name: string) => {
    const link = document.createElement('a')
    link.href = getFileUrl(name, file.workspace)
    link.download = name
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  const handleDownload = () => handleDownloadFile(file.name)

  const critiqueFilename = (() => {
    if (
      file.type !== 'image'
      || !meta
      || meta.source !== 'sidecar'
      || file.name.includes('/')
      || file.name.includes('\\')
    ) return null
    const match = /^(.+)\.(?:png|jpe?g|webp)$/i.exec(file.name)
    if (!match) return null
    const expectedName = `${match[1]}_critique.txt`
    return meta.model_details?.image_review === expectedName ? expectedName : null
  })()

  return (
    <div
      ref={itemRef}
      data-feed-index={index}
      data-output-name={file.name}
      data-director-pipeline-id={file.director_pipeline_id || undefined}
      data-director-clip-index={file.director_clip_index ?? undefined}
      style={style}
      className={`rounded-xl border-2 overflow-visible transition-colors ${showActionMenu ? 'z-40' : 'z-0'} ${
        // Active frame: theme-aware bezel via frame-active-gradient.
        //
        // Default theme: linear gradient with both stops set to
        // accent-blue → reads as a flat 2px blue ring (preserves
        // prior visual exactly).
        //
        // Golden Hour: a conic-gradient override (see index.css)
        // sweeps "spotlight stops" around the perimeter — bright
        // orange / gold / ember at three asymmetric angles, with
        // bg-primary in between so those sections of the border
        // blend into the surrounding panel. The effect reads as
        // "stage lights catching the edge of the asset at random
        // points" rather than a uniform halo or solid line.
        //
        // shadow-active-ring is now minimal (just a 6px / 15% wash)
        // because the visual character lives ON the bezel itself,
        // not as an outward glow.
        isActive
          ? 'border-transparent frame-active-gradient shadow-active-ring'
          : 'border-border bg-bg-tertiary'
      } ${isDirectorChild ? 'ml-2 md:ml-4 ring-1 ring-inset ring-accent-blue/20' : ''}`}
      onClick={handleSelect}
    >
      {/* Media player — bg-media-canvas keeps the letterbox dark even on light themes */}
      <div
        className="relative flex aspect-video w-full items-center justify-center overflow-hidden rounded-t-[10px] bg-media-canvas"
        style={{ aspectRatio: file.type === 'video' ? videoFit.frameAspect : undefined }}
      >
        {file.type === 'video' ? (
          <video
            ref={videoRef}
            key={fileIdentity}
            src={file.url}
            poster={posterSize ? getVideoPosterUrl(file.url, posterSize) ?? undefined : undefined}
            preload="none"
            controls
            loop
            playsInline
            className="w-full h-full object-contain"
            muted={!isActive}
            data-gallery-media="true"
            onPlay={handlePlaybackStart}
            onLoadedMetadata={videoFit.onLoadedMetadata}
          />
        ) : file.type === 'audio' ? (
          <GalleryAudioPlayer key={file.url} audioRef={audioRef} name={file.name} src={file.url} onPlay={handlePlaybackStart} />
        ) : onOpenViewer ? (
          <button type="button" className="h-full w-full cursor-zoom-in focus-visible:outline-2 focus-visible:outline-accent-blue"
            aria-label={`Enlarge ${file.name}`} title="Click to enlarge"
            onClick={event => { event.stopPropagation(); handleSelect(); onOpenViewer(file) }}>
            <RetryImage key={file.url} url={file.url} alt={file.name} />
          </button>
        ) : (
          <RetryImage key={file.url} url={file.url} alt={file.name} />
        )}
        {file.type === 'video' && (
          <MediaDurationBadge seconds={mediaDuration} className="left-2 top-2 px-1.5 py-1 text-[10px]" />
        )}
        {isDirectorChild && (
          <span className="absolute bottom-2 left-2 rounded-md border border-accent-blue/35 bg-black/70 px-2 py-1 text-[10px] font-medium text-blue-100">
            Clip {(file.director_clip_index ?? 0) + 1}
          </span>
        )}
        {file.type === 'video' && onOpenViewer && (
          <button type="button" className="absolute top-2 right-2 rounded-lg bg-black/65 p-2 text-white hover:bg-black/85"
            aria-label="Open full-screen gallery" title="Open full-screen gallery"
            onClick={event => { event.stopPropagation(); handleSelect(); onOpenViewer(file, {currentTime: videoRef.current?.currentTime}) }}>
            <Maximize2 size={17} />
          </button>
        )}
      </div>

      {/* Inline info bar */}
      <div className="px-3 py-2 flex items-center gap-2 min-h-[40px]">
        {imageStartFile && (
          <img
            src={getUploadUrl(imageStartFile)}
            alt="Start"
            className="w-7 h-7 rounded border border-border object-cover shrink-0"
            title="Start image"
          />
        )}
        {imageEndFile && (
          <img
            src={getUploadUrl(imageEndFile)}
            alt="End"
            className="w-7 h-7 rounded border border-border object-cover shrink-0"
            title="End image"
          />
        )}

        <div className="flex-1 min-w-0">
          {params ? (
            <>
              <div className="text-xs text-text-secondary truncate">
                {modelLabel && <span className="font-medium" title={modelType}>{modelLabel}</span>}
                {modelType === 'ace_music_v1_flash' && (
                  <> &middot; <a href="https://acemusic.ai" target="_blank" rel="noreferrer" className="underline underline-offset-2">ACE Music</a></>
                )}
                {resolution && <span className="text-text-muted"> &middot; {resolution}</span>}
                {seed != null && seed >= 0 && <span className="text-text-muted"> &middot; seed {seed}</span>}
                {generationTime != null && (
                  <span
                  className="text-text-muted"
                  title={meta?.generation_time_basis === 'active'
                    ? 'Generation time (excluding queue wait and model loading)'
                    : 'Recorded generation time'}
                  >
                    {' '}&middot; {formatGenerationDuration(generationTime)}
                  </span>
                )}
                {clipIndex != null && clipTotal != null && (
                  <span className="text-accent-blue"> &middot; clip {clipIndex + 1}/{clipTotal}</span>
                )}
              </div>
              {cardPrompt && (
                <div className="text-[11px] text-text-muted truncate mt-0.5" title={cardPrompt}>
                  {effectiveWindowPrompts.length > 0 && (
                    <span className="text-accent-blue">
                      {generatedWindowPrompts ? 'AI window 1' : 'Window 1'} &middot;{' '}
                    </span>
                  )}
                  {cardPrompt}
                </div>
              )}
            </>
          ) : metaLoaded ? (
            <div className="text-[11px] text-text-muted truncate">{file.name}</div>
          ) : (
            <div className="text-[11px] text-text-muted animate-pulse">Loading...</div>
          )}
          {mediaTimestamp && (
            <div className="mt-0.5 truncate text-[10px] text-text-muted" title={`${mediaTimestamp.label} · ${mediaTimestamp.exact}`}>
              {mediaTimestamp.compact}
            </div>
          )}
        </div>

        {browsingAllFolders && file.workspace && (
          <button
            className="max-w-[100px] shrink-0 truncate text-[11px] text-accent-blue hover:underline"
            title={`Open ${file.workspace}`}
            onClick={event => { event.stopPropagation(); void switchWorkspace(file.workspace!) }}
          >{file.workspace}</button>
        )}

        {/* Four persistent controls; secondary actions are labeled in More. */}
        <div ref={actionMenuRef} className="relative flex shrink-0 items-center gap-0.5" onClick={e => e.stopPropagation()}>
          <button
              onClick={() => {
                onActivate(index)
                setShowDetails(value => !value)
                setShowActionMenu(false)
                setShowMoveMenu(false)
              }}
              className={`rounded-lg p-1.5 transition-colors ${
                showDetails
                  ? 'bg-bg-active text-accent-blue'
                  : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary'
              }`}
              title={showDetails ? 'Hide media details' : 'Show media details'}
              aria-label={showDetails ? 'Hide media details' : 'Show media details'}
              aria-expanded={showDetails}
            >
              <span className="flex items-center gap-0.5">
                <Info size={14} />
                {showDetails ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
              </span>
          </button>
          {params && (
            <button
              onClick={() => {
                setShowActionMenu(false)
                setShowMoveMenu(false)
                handleLoadSettings()
              }}
              className="rounded-lg p-1.5 text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
              title={comfyWorkflowId ? 'Use ComfyUI settings' : 'Load settings'}
              aria-label={comfyWorkflowId ? 'Use ComfyUI settings' : 'Load settings'}
            >
              <Pencil size={14} />
            </button>
          )}
          {!browsingUploads && (
            <button
              onClick={() => toggleFavorite(file.name, file.workspace)}
              className={`rounded-lg p-1.5 transition-colors ${
                file.favorite
                  ? 'text-red-400 hover:text-red-300'
                  : 'text-text-secondary hover:bg-bg-hover hover:text-red-400'
              }`}
              title={file.favorite ? 'Remove from favorites' : 'Add to favorites'}
              aria-label={file.favorite ? 'Remove from favorites' : 'Add to favorites'}
            >
              <Heart size={14} fill={file.favorite ? 'currentColor' : 'none'} />
            </button>
          )}
          <button
            ref={actionMenuButtonRef}
            onClick={() => {
              onActivate(index)
              setShowActionMenu(value => !value)
              setShowMoveMenu(false)
            }}
            className={`rounded-lg p-1.5 transition-colors ${
              showActionMenu
                ? 'bg-bg-active text-accent-blue'
                : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary'
            }`}
            title="More clip actions"
            aria-label="More clip actions"
            aria-haspopup="menu"
            aria-expanded={showActionMenu}
          >
            <MoreHorizontal size={15} />
          </button>

          {showActionMenu && createPortal(
            <div
              ref={actionMenuPopupRef}
              role="menu"
              aria-label="Clip actions"
              tabIndex={-1}
              className="fixed z-[60] overflow-y-auto overscroll-contain rounded-xl border border-border bg-bg-secondary p-1.5 shadow-2xl outline-none"
            >
              <div className="px-2 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-text-muted">
                Clip actions
              </div>
              {file.type !== 'audio' && onOpenViewer && (
                <button type="button" role="menuitem"
                  onClick={() => { setShowActionMenu(false); onOpenViewer(file, {currentTime: videoRef.current?.currentTime}) }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary hover:bg-bg-hover hover:text-text-primary">
                  <Maximize2 size={14} className="text-accent-blue" /><span>Open full-screen gallery</span>
                </button>
              )}
              {file.type === 'image' && onOpenViewer && (
                <button type="button" role="menuitem"
                  onClick={() => { setShowActionMenu(false); onOpenViewer(file, {compare: true}) }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary hover:bg-bg-hover hover:text-text-primary">
                  <Columns2 size={14} className="text-accent-blue" /><span>Compare images</span>
                </button>
              )}
              {file.type === 'image' && (
                <button type="button" role="menuitem" onClick={async () => {
                  setShowActionMenu(false)
                  const asset = { id: file.url, url: file.url, label: file.name }
                  const edit = useStudioImageEdit.getState()
                  const studio = useStore.getState()
                  const editMeta = meta ?? await fetchOutputMetadata(file.name, file.workspace ?? studio.activeWorkspace).catch(() => null)
                  const receipt = readStudioImageEditReceipt((editMeta?.params as Record<string, unknown> | undefined)?._studio_image_edit)
                  studio.setSidebarMode('studio')
                  studio.setStudioImageWorkflow('image_edit')
                  studio.setSidebarOpen(false)
                  if (receipt) edit.reopen(receipt, asset)
                  else edit.begin(asset)
                }} className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary hover:bg-bg-hover hover:text-text-primary">
                  <WandSparkles size={14} className="text-accent-blue" /><span>Edit Image</span>
                </button>
              )}
              {file.type === 'video' && (
                <button
                  role="menuitem"
                  onClick={() => { setShowActionMenu(false); setShowFaceRefiner(true) }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                >
                  <ScanFace size={14} className="text-accent-blue" />
                  <span>Refine faces</span>
                </button>
              )}
              {params && (
                <button
                  role="menuitem"
                  onClick={() => {
                    setShowActionMenu(false)
                    setShowSaveRecipe(true)
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                >
                  <BookMarked size={14} className="text-accent-blue" />
                  <span>Save as Recipe</span>
                </button>
              )}
              {params && (
                <button
                  role="menuitem"
                  onClick={() => {
                    setShowActionMenu(false)
                    handleReroll()
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                >
                  <RefreshCw size={14} />
                  <span>Regenerate with same settings</span>
                </button>
              )}
              {params && file.type === 'video' && (
                <button
                  role="menuitem"
                  onClick={() => {
                    setShowActionMenu(false)
                    openRetakeDialog(file.name, file.workspace, file.path)
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-indicator-warning"
                >
                  <Scissors size={14} />
                  <span>Retake a time region</span>
                </button>
              )}
              {params && file.type === 'video' && (
                <button
                  role="menuitem"
                  onClick={() => {
                    setShowActionMenu(false)
                    handleContinueFrom()
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-accent-blue"
                >
                  <FastForward size={14} />
                  <span>Extend this video</span>
                </button>
              )}
              {(groupId || file.director_pipeline_id) && file.type === 'video' && (
                <button
                  role="menuitem"
                  onClick={async () => { if (await handleRejoin()) setShowActionMenu(false) }}
                  disabled={rejoining}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-accent-blue transition-colors hover:bg-bg-hover disabled:opacity-50"
                >
                  {rejoining ? <Loader2 size={14} className="animate-spin" /> : <Combine size={14} />}
                  <span>{file.director_pipeline_id ? 'Rejoin Director shots' : `Rejoin all ${clipTotal} clips`}</span>
                </button>
              )}
              {childRejoinError && (
                <p role="alert" className="px-2.5 py-2 text-xs text-red-400">{childRejoinError}</p>
              )}
              {params && prompt && (
                <button
                  role="menuitem"
                  onClick={handleCopyPrompt}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                >
                  {copied ? <Check size={14} className="text-accent-green" /> : <Copy size={14} />}
                  <span>{copied ? 'Prompt copied' : 'Copy prompt'}</span>
                </button>
              )}
              {inputTargets
                .filter(target => target.kind === file.type || (file.type === 'video' && target.kind === 'image'))
                .map(target => (
                <button
                  key={target.id}
                  role="menuitem"
                  onClick={() => void handleSendToInput(target, file.type === 'video' && target.kind === 'image')}
                  disabled={!!sendingToInput || receivingGalleryInput || !!target.disabledReason}
                  title={target.disabledReason}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-accent-blue disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {sendingToInput === target.id ? <Loader2 size={14} className="animate-spin shrink-0" />
                    : sentToInput === target.id ? <Check size={14} className="text-accent-green shrink-0" />
                      : <ArrowLeftToLine size={14} className="shrink-0" />}
                  <span>{file.type === 'video'
                    ? `Use ${target.kind === 'image' ? 'current frame' : 'video'} as ${target.label}`
                    : `Use ${file.type === 'audio' ? 'audio ' : ''}as ${target.label}`}</span>
                </button>
              ))}
              {inputError && <p role="alert" className="px-2.5 py-2 text-xs text-red-400">{inputError}</p>}
              <button
                role="menuitem"
                onClick={() => {
                  handleDownload()
                  setShowActionMenu(false)
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
              >
                <Download size={14} />
                <span>Download</span>
              </button>
              {critiqueFilename && (
                <button
                  role="menuitem"
                  onClick={() => {
                    handleDownloadFile(critiqueFilename)
                    setShowActionMenu(false)
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                >
                  <Download size={14} />
                  <span>Download critique</span>
                </button>
              )}
              {!browsingUploads && (
                <>
                  <button
                    role="menuitem"
                    onClick={() => setShowMoveMenu(value => !value)}
                    disabled={moving}
                    className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary disabled:opacity-50"
                    aria-expanded={showMoveMenu}
                  >
                    {moving ? <Loader2 size={14} className="animate-spin text-accent-blue" /> : <FolderInput size={14} />}
                    <span className="flex-1">Move to workspace</span>
                    {showMoveMenu ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                  </button>
                  {showMoveMenu && (
                    <div className="mx-2 mb-1 overflow-hidden rounded-lg border border-border bg-bg-tertiary">
                      {workspaces.filter(ws => ws.name !== (file.workspace || activeWorkspace)).map(ws => (
                        <button
                          key={ws.name}
                          role="menuitem"
                          onClick={() => handleMove(ws.name)}
                          className="w-full px-3 py-2 text-left text-[11px] text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
                        >
                          {ws.name}
                        </button>
                      ))}
                      {workspaces.filter(ws => ws.name !== (file.workspace || activeWorkspace)).length === 0 && (
                        <div className="px-3 py-2 text-[10px] text-text-muted">No other workspaces</div>
                      )}
                    </div>
                  )}
                </>
              )}
              <button
                role="menuitem"
                onClick={() => void handleDelete()}
                disabled={deleting}
                className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs transition-colors disabled:opacity-50 ${
                  confirmDelete
                    ? 'bg-red-500/15 text-red-400 hover:bg-red-500/25'
                    : 'text-text-secondary hover:bg-bg-hover hover:text-red-400'
                }`}
              >
                {deleting ? <Loader2 size={14} className="animate-spin" /> : <Trash2 size={14} />}
                <span>{deleting ? 'Deleting…' : confirmDelete
                  ? `Click again to delete ${browsingUploads ? 'upload' : 'output'}`
                  : browsingUploads ? 'Delete upload' : 'Delete output'}</span>
              </button>
              {browsingUploads && (
                <p className="px-2.5 pb-1 text-[10px] leading-relaxed text-text-muted">
                  Removes this source file from Uploads. Completed outputs stay.
                </p>
              )}
              {deleteError && <p role="alert" className="px-2.5 py-2 text-xs text-red-400">{deleteError}</p>}
            </div>, document.body
          )}
        </div>
      </div>
      {directorGroup && (
        <div
          className="flex flex-wrap items-center gap-2 border-t border-border/80 bg-accent-blue/[0.035] px-3 py-2"
          data-director-group-id={directorGroup.pipeline_id}
          onClick={event => event.stopPropagation()}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2 text-[11px] text-text-muted">
            <Combine size={13} className="shrink-0 text-accent-blue" />
            <span className="truncate">Director project · {directorGroup.clip_count} clips</span>
          </div>
          <button
            type="button"
            aria-expanded={!!directorGroupState?.expanded}
            onClick={() => void setDirectorGalleryGroupExpanded(
              file,
              directorGroupState?.error ? true : !directorGroupState?.expanded,
              !!directorGroupState?.error,
            )}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-accent-blue transition-colors hover:bg-accent-blue/10 disabled:opacity-50"
            disabled={!!directorGroupState?.loading}
          >
            {directorGroupState?.loading
              ? <Loader2 size={12} className="animate-spin" />
              : directorGroupState?.expanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
            {directorGroupState?.loading
              ? 'Loading clips…'
              : directorGroupState?.error
                ? 'Retry loading clips'
                : directorGroupState?.expanded
                ? 'Hide clips'
                : `Show ${directorGroup.clip_count} clips`}
          </button>
          <button
            type="button"
            onClick={() => void handleEditDirectorShots()}
            disabled={directorGroupAction !== null}
            className="rounded-md px-2 py-1 text-[11px] text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary disabled:opacity-50"
          >
            {directorGroupAction === 'edit' ? 'Opening…' : 'Edit Director shots'}
          </button>
          <button
            type="button"
            onClick={() => void handleRejoinDirectorGroup()}
            disabled={directorGroupAction !== null}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-text-secondary transition-colors hover:bg-bg-hover hover:text-accent-blue disabled:opacity-50"
          >
            {directorGroupAction === 'rejoin'
              ? <Loader2 size={12} className="animate-spin" />
              : <Combine size={12} />}
            {directorGroupAction === 'rejoin' ? 'Rejoining…' : 'Rejoin'}
          </button>
          {directorGroupState?.error && (
            <p className="basis-full text-[10px] text-red-400" role="alert">{directorGroupState.error}</p>
          )}
          {directorGroupFeedback && (
            <p className="basis-full text-[10px] text-text-muted" role="status" aria-live="polite">
              {directorGroupFeedback}
            </p>
          )}
        </div>
      )}
      {showDetails && (
        <div
          className="rounded-b-[10px] border-t border-border bg-bg-secondary/70 px-3 py-3"
          onClick={event => event.stopPropagation()}
        >
          <MediaMetadataDetails file={file} metadata={meta} />
          {params && <>
          <div className="flex flex-wrap gap-1.5 mb-3">
            {h3Workflow && (
              <span className="rounded-full border border-border bg-bg-tertiary px-2 py-0.5 text-[10px] text-text-secondary">
                {h3Workflow}
              </span>
            )}
            {resolution && !actualResolution && (
              <span className="rounded-full border border-border bg-bg-tertiary px-2 py-0.5 text-[10px] text-text-secondary">
                {resolution}
              </span>
            )}
            {inferenceSteps != null && (
              <span className="rounded-full border border-border bg-bg-tertiary px-2 py-0.5 text-[10px] text-text-secondary">
                {inferenceSteps} steps
              </span>
            )}
            {isMultiWindow && (
              <span className="rounded-full border border-border bg-bg-tertiary px-2 py-0.5 text-[10px] text-text-secondary">
                {windowCount} windows
              </span>
            )}
            {isMultiWindow && sceneDurationSeconds > 0 && (
              <span className="rounded-full border border-border bg-bg-tertiary px-2 py-0.5 text-[10px] text-text-secondary">
                {formatDuration(sceneDurationSeconds, true)} scene
              </span>
            )}
            {optimizationLabels.map(label => (
              <span
                key={label}
                className="rounded-full border border-accent-blue/30 bg-accent-blue/10 px-2 py-0.5 text-[10px] text-accent-blue"
              >
                {label}
              </span>
            ))}
          </div>

          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-[11px]">
            <dt className="text-text-muted">Model</dt>
            <dd className="text-text-secondary break-words">{modelLabel || modelType || 'Unknown'}</dd>
            {meta?.model_details?.sample_rate && <>
              <dt className="text-text-muted">Audio</dt>
              <dd className="text-text-secondary">{meta.model_details.sample_rate / 1000} kHz · {meta.model_details.channels === 2 ? 'stereo' : `${meta.model_details.channels} channel`}</dd>
            </>}
            {meta?.model_details?.speech_generation && <>
              <dt className="text-text-muted">Speech parts</dt>
              <dd className={meta.model_details.speech_generation.incomplete ? 'text-amber-400' : 'text-text-secondary'}>
                {meta.model_details.speech_generation.completed_chunks ?? 0} / {meta.model_details.speech_generation.total_chunks ?? 0} generated
                {meta.model_details.speech_generation.incomplete ? ' · Partial output' : ''}
                {meta.model_details.speech_generation.warnings?.map((warning, index) => <p key={index} className="mt-1 text-amber-400">{warning}</p>)}
              </dd>
            </>}
            {(meta?.model_details?.artists?.length || meta?.model_details?.artist) && <>
              <dt className="text-text-muted">Music LoRAs</dt>
              <dd className="break-words text-text-secondary">
                {(meta.model_details.artists?.length ? meta.model_details.artists : [meta.model_details.artist!]).map(artist =>
                  <div key={artist.id}>{artist.name} · strength {artist.strength}</div>)}
              </dd>
            </>}
            {meta?.model_details?.instrumental && <>
              <dt className="text-text-muted">Instrumental</dt>
              <dd className="text-text-secondary">Instrumental LoRA · strength {meta.model_details.instrumental.strength} · Melody and chords</dd>
            </>}
            {meta?.model_details?.plan?.abc && <>
              <dt className="text-text-muted">Composition</dt>
              <dd className="min-w-0 text-text-secondary"><details><summary className="cursor-pointer">View ABC score</summary><pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words text-[10px]">{meta.model_details.plan.abc}</pre></details></dd>
            </>}
            {h3Workflow && (
              <>
                <dt className="text-text-muted">Workflow</dt>
                <dd className="text-text-secondary">{h3Workflow}</dd>
              </>
            )}
            {resolution && !actualResolution && (
              <>
                <dt className="text-text-muted">Resolution</dt>
                <dd className="text-text-secondary">{resolution}</dd>
              </>
            )}
            {inferenceSteps != null && (
              <>
                <dt className="text-text-muted">Sampling</dt>
                <dd className="text-text-secondary">
                  {inferenceSteps} steps{guidanceScale != null ? ` · guidance ${guidanceScale}` : ''}
                </dd>
              </>
            )}
            {kreaIdentity && (
              <>
                <dt className="text-text-muted">Subject likeness</dt>
                <dd className="text-text-secondary">{kreaIdentity.krea2_ref_boost}</dd>
                {kreaReferenceCount > 1 && <>
                  <dt className="text-text-muted">Scene likeness</dt>
                  <dd className="text-text-secondary">{kreaIdentity.krea2_ref_boost_a}</dd>
                </>}
                <dt className="text-text-muted">Grounding resolution</dt>
                <dd className="text-text-secondary">{kreaIdentity.krea2_grounding_px}px</dd>
              </>
            )}
            {isMultiWindow && (
              <>
                <dt className="text-text-muted">Sequence</dt>
                <dd className="text-text-secondary">
                  {windowCount} windows
                  {completedWindowCount > 0 && completedWindowCount < windowCount
                    ? ` · ${completedWindowCount} completed`
                    : ''}
                </dd>
              </>
            )}
            {isMultiWindow && sceneDurationSeconds > 0 && (
              <>
                <dt className="text-text-muted">Scene duration</dt>
                <dd className="text-text-secondary">
                  {formatDuration(sceneDurationSeconds, true)}
                </dd>
              </>
            )}
            {isMultiWindow && totalWindowGenerationSeconds > 0 && (
              <>
                <dt className="text-text-muted">Total render</dt>
                <dd className="text-text-secondary">
                  {formatGenerationDuration(totalWindowGenerationSeconds)}
                </dd>
              </>
            )}
            {singleWindowGenerationSeconds > 0 && (
              <>
                <dt className="text-text-muted">Generation time</dt>
                <dd
                  className="text-text-secondary"
                  title={meta?.generation_time_basis === 'active'
                    ? 'Generation time excluding queue wait and model loading'
                    : 'Recorded generation time'}
                >
                  {formatGenerationDuration(singleWindowGenerationSeconds)}
                </dd>
              </>
            )}
            {seed != null && seed >= 0 && (
              <>
                <dt className="text-text-muted">Seed</dt>
                <dd className="text-text-secondary">{seed}</dd>
              </>
            )}
            {optimizationLabels.length > 0 && (
              <>
                <dt className="text-text-muted">Optimizations</dt>
                <dd className="text-text-secondary">{optimizationLabels.join(' · ')}</dd>
              </>
            )}
            {turboEnabled && turboPreset && (
              <>
                <dt className="text-text-muted">Turbo preset</dt>
                <dd className="break-words text-text-secondary">{turboPreset}</dd>
              </>
            )}
            {firstBlockEnabled && (
              <>
                <dt className="text-text-muted">Cache tuning</dt>
                <dd className="text-text-secondary">
                  threshold {String(params.skip_steps_multiplier ?? 'default')}
                  {params.skip_steps_start_step_perc != null
                    ? ` · starts at ${String(params.skip_steps_start_step_perc)}%`
                    : ''}
                </dd>
              </>
            )}
          </dl>

          {isMultiWindow && (
            <div className="mt-3 rounded-lg border border-border bg-bg-tertiary/70 p-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-[10px] font-medium uppercase tracking-wide text-text-muted">
                  Window timing
                </div>
                <div className="text-[10px] text-text-muted">
                  {windowCount} windows
                  {sceneDurationSeconds > 0
                    ? ` · ${formatDuration(sceneDurationSeconds, true)} scene`
                    : ''}
                  {totalWindowGenerationSeconds > 0
                    ? ` · ${formatGenerationDuration(totalWindowGenerationSeconds)} render`
                    : ''}
                </div>
              </div>
              {timedWindowSeconds.length > 0 ? (
                <div className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                  {timedWindowSeconds.map((seconds, windowIndex) => (
                    <div
                      key={`window-timing-${windowIndex}`}
                      className="flex items-center justify-between gap-2 rounded-md border border-border/70 bg-bg-secondary px-2 py-1.5 text-[10px]"
                    >
                      <span className="text-text-muted">Window {windowIndex + 1}</span>
                      <span className="font-medium text-text-secondary">
                        {formatGenerationDuration(seconds)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="mt-2 text-[10px] leading-relaxed text-text-muted">
                  Per-window completion times are recorded for new multi-window generations.
                </div>
              )}
            </div>
          )}

          {activeLoras.length > 0 && (
            <div className="mt-3">
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wide text-text-muted">Active LoRAs</div>
              <div className="space-y-1">
                {activeLoras.map((lora, loraIndex) => (
                  <div key={`${lora}-${loraIndex}`} className="flex gap-2 text-[11px]">
                    <span className="min-w-0 flex-1 break-all text-text-secondary">{lora}</span>
                    {loraWeights[loraIndex] && (
                      <span className="shrink-0 text-text-muted">{loraWeights[loraIndex]}x</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {prompt && (
            <div className="mt-3">
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="text-[10px] font-medium uppercase tracking-wide text-text-muted">
                  {effectiveWindowPrompts.length > 0 ? 'Source prompt' : originalPrompt && originalPrompt.trim() !== prompt.trim() ? 'Enhanced prompt' : 'Prompt'}
                </span>
                <button
                  type="button"
                  onClick={handleCopyPrompt}
                  className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-text-muted hover:bg-bg-hover hover:text-text-primary"
                >
                  {copied ? <Check size={10} className="text-accent-green" /> : <Copy size={10} />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
              </div>
              <div className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-bg-tertiary p-2 text-[11px] leading-relaxed text-text-secondary">
                {prompt}
              </div>
            </div>
          )}
          {originalPrompt && originalPrompt.trim() !== prompt.trim() && (
            <div className="mt-3">
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="text-[10px] font-medium uppercase tracking-wide text-text-muted">Original prompt</span>
                <button
                  type="button"
                  onClick={handleCopyOriginalPrompt}
                  className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-text-muted hover:bg-bg-hover hover:text-text-primary"
                  title="Copy original prompt"
                  aria-label="Copy original prompt"
                >
                  {copiedOriginalPrompt ? <Check size={10} className="text-accent-green" /> : <Copy size={10} />}
                  {copiedOriginalPrompt ? 'Copied' : 'Copy'}
                </button>
              </div>
              <div className="max-h-28 overflow-y-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-bg-tertiary p-2 text-[11px] leading-relaxed text-text-secondary">
                {originalPrompt}
              </div>
            </div>
          )}
          {effectiveWindowPrompts.length > 0 && (
            <div className="mt-3">
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wide text-text-muted">
                {windowPromptsHeading} ({effectiveWindowPrompts.length})
              </div>
              <div className="space-y-2">
                {effectiveWindowPrompts.map((windowPrompt, windowIndex) => (
                  <details
                    key={`effective-window-${windowIndex}`}
                    className="overflow-hidden rounded-lg border border-border bg-bg-tertiary"
                    open={effectiveWindowPrompts.length <= 2}
                  >
                    <summary className="cursor-pointer select-none px-2 py-1.5 text-[11px] font-medium text-text-secondary hover:bg-bg-hover">
                      Window {windowIndex + 1}
                    </summary>
                    <div className="whitespace-pre-wrap break-words border-t border-border px-2 py-2 text-[11px] leading-relaxed text-text-secondary">
                      {windowPrompt}
                    </div>
                  </details>
                ))}
              </div>
            </div>
          )}
          {h3PlanningWarnings.length > 0 && (
            <div className="mt-3 rounded-lg border border-amber-500/25 bg-amber-500/10 p-2">
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wide text-amber-300">
                Planning notes
              </div>
              {h3PlanningWarnings.map((warning, warningIndex) => (
                <div key={`h3-planning-warning-${warningIndex}`} className="text-[11px] leading-relaxed text-text-secondary">
                  {warning}
                </div>
              ))}
              {h3PlanningDiagnostics.length > 0 && (
                <details className="mt-1 text-[10px] text-text-muted">
                  <summary className="cursor-pointer select-none">Why repair was needed</summary>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4">
                    {h3PlanningDiagnostics.map((diagnostic, diagnosticIndex) => (
                      <li key={`h3-planning-diagnostic-${diagnosticIndex}`}>{diagnostic}</li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          )}
          {h3PlanningNotes.length > 0 && (
            <div className="mt-3 rounded-lg border border-border bg-bg-tertiary p-2">
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wide text-text-muted">
                H3 timing notes
              </div>
              {h3PlanningNotes.map((note, noteIndex) => (
                <div key={`h3-planning-note-${noteIndex}`} className="text-[11px] leading-relaxed text-text-secondary">
                  {note}
                </div>
              ))}
            </div>
          )}
          </>}
        </div>
      )}
      {showSaveRecipe && (
        <SaveRecipeDialog
          defaultNsfw={nsfwMode}
          onCancel={() => setShowSaveRecipe(false)}
          onSave={async (name, description, nsfw) => {
            await saveRecipeFromOutput(file.name, name, description, nsfw, file.workspace)
            setShowSaveRecipe(false)
          }}
        />
      )}
      {showFaceRefiner && (
        <FaceRefinerDialog initialSource={{ path: file.path || file.name, name: file.name, url: file.url }} onClose={() => setShowFaceRefiner(false)} />
      )}
      {trimInput && (
        <MediaTrimDialog
          source={trimInput.source}
          targetId={trimInput.target.id}
          targetLabel={trimInput.target.label}
          onClose={() => setTrimInput(null)}
          onUse={async media => {
            await acceptGalleryMedia(trimInput.target, media)
            setTrimInput(null)
          }}
        />
      )}
    </div>
  )
}
