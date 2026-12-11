import { useState, useRef, useEffect, useLayoutEffect, useContext, useCallback } from 'react'
import { Sparkles, Loader2, ChevronDown, ChevronUp, Brain, PenLine, RefreshCw, Check } from 'lucide-react'
import { canEnhanceOnGeneration, shouldEnhanceOnGeneration, useStore } from '../../stores/useStore'
import {
  effectiveH3OmniSequenceFrames,
  h3MaximumFrames,
  h3OmniSequenceWindowCount,
  h3TimelineFrames,
} from '../../lib/h3Memory'
import {
  continuationFirstWindowFrames,
  durationWindowPlan,
} from '../../lib/durationPlanning'
import {
  h3SlidingWindowPlanMatchesTiming,
  normalizeSlidingWindowFrames,
  normalizeSlidingWindowOverlap,
  resolveH3StoryboardDiscardFrames,
} from '../../lib/h3WindowTiming'
import { ComposerContext, ComposerToolbarItem } from './SidebarPanels'
import { EnhancementBadge } from './EnhancementBadge'
import { fetchWriterDrafts } from '../../api/client'
import { LoadWriterDraftHistory } from '../WriterDraftHistory'
import { SidebarMenu } from './SidebarMenu'
import { Flux3PromptHelper } from './Flux3PromptHelper'
import { MossImagePromptHelper } from './MossImagePromptHelper'
import { Ideogram46Layout } from './Ideogram46Layout'

const placeholders: Record<string, string> = {
  image: 'Describe your image...',
  video: 'Describe your video...',
  audio: 'Enter text to speak or describe audio...',
  avatar: 'Describe the finished video...',
}

/** Lightweight display-only estimate for reviewed AI window prompts. */
function estimateH3TextTokens(value: string): number {
  const lexical = value.match(/[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|[^\w\s]/g)?.length ?? 0
  return Math.ceil(lexical * 1.25) + (value.trim() ? 8 : 0)
}

function useAutoGrowingTextarea(value: string, enabled = true, overlay = false) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const fitToContent = useCallback(() => {
    const textarea = textareaRef.current
    if (!textarea || !enabled) return
    textarea.style.overflowY = 'hidden'
    textarea.style.height = 'auto'
    // scrollHeight includes padding but not the two one-pixel borders used
    // by these border-box textareas. Include them so the final line is visible.
    textarea.style.height = `${textarea.scrollHeight + 2}px`
  }, [enabled])

  useLayoutEffect(fitToContent, [value, fitToContent, overlay])
  // The dock's hidden text mirror owns its height. Clear the expanded editor's
  // measurements on return so the ordinary prompt follows that CSS layout.
  useLayoutEffect(() => {
    if (enabled) return
    textareaRef.current?.style.removeProperty('height')
    textareaRef.current?.style.removeProperty('overflow-y')
  }, [enabled])
  useEffect(() => {
    if (!enabled) return
    window.addEventListener('resize', fitToContent)
    return () => window.removeEventListener('resize', fitToContent)
  }, [enabled, fitToContent])

  return textareaRef
}

function H3WindowPromptTextarea({
  value,
  onChange,
  readOnly,
  title,
  active,
}: {
  value: string
  onChange: (value: string) => void
  readOnly: boolean
  title: string
  active: boolean
}) {
  const textareaRef = useAutoGrowingTextarea(value)

  return (
    <textarea
      ref={textareaRef}
      rows={1}
      value={value}
      onChange={event => onChange(event.target.value)}
      readOnly={readOnly}
      title={title}
      className={`w-full min-h-[92px] resize-none overflow-hidden bg-bg-secondary border rounded px-2 py-1.5 text-[10px] leading-relaxed text-text-secondary focus:outline-none focus:border-accent-blue ${
        active ? 'border-accent-blue/70 bg-accent-blue/5' : 'border-border'
      }`}
    />
  )
}

function useEnhanceStatus(isEnhancing: boolean) {
  const [status, setStatus] = useState<{ phase: 'loading' | 'thinking' | 'writing' | 'idle'; chars: number }>({ phase: 'idle', chars: 0 })

  useEffect(() => {
    if (!isEnhancing) return
    let active = true
    queueMicrotask(() => {
      if (active) setStatus({ phase: 'loading', chars: 0 })
    })
    const poll = async () => {
      let streamStarted = false
      while (active) {
        try {
          // Check if LLM is still loading
          if (!streamStarted) {
            const llmRes = await fetch('/api/v1/llm/status')
            if (llmRes.ok && active) {
              const llmData = await llmRes.json()
              if (!llmData.loaded) {
                setStatus({ phase: 'loading', chars: 0 })
                await new Promise(r => setTimeout(r, 800))
                continue
              }
            }
          }
          const res = await fetch('/api/v1/llm/stream-status')
          if (res.ok && active) {
            const data = await res.json()
            const text = (data.text || '') as string
            if (text.length > 0) streamStarted = true
            const hasThinking = text.includes('<think>') || text.includes('<thinking>')
            const thinkingClosed = text.includes('</think>') || text.includes('</thinking>')
            if (hasThinking && !thinkingClosed) {
              setStatus({ phase: 'thinking', chars: text.length })
            } else if (text.length > 0) {
              setStatus({ phase: 'writing', chars: text.length })
            } else if (!streamStarted) {
              setStatus({ phase: 'loading', chars: 0 })
            }
            // This finishes one model call. A long script or a repair can
            // start another call while the outer enhancement is still active.
            // Poll until isEnhancing changes, including stale done responses
            // from the previous request while a new model is loading.
          }
        } catch { /* ignore */ }
        await new Promise(r => setTimeout(r, 800))
      }
    }
    poll()
    return () => { active = false }
  }, [isEnhancing])

  return isEnhancing ? status : { phase: 'idle' as const, chars: 0 }
}

export function PromptInput() {
  const composer = useContext(ComposerContext)
  const compact = !!composer && !composer.expanded
  const prompt = useStore(s => s.params.prompt)
  const setParam = useStore(s => s.setParam)
  const generationMode = useStore(s => s.generationMode)
  const imageWorkflow = useStore(s => s.studioImageWorkflow)
  const isImageEdit = generationMode === 'image' && imageWorkflow === 'image_edit'
  const hasImageReferences = useStore(s => s.imageRefs.length > 0)
  const selectedModel = useStore(s => s.models.find(model => model.model_type === s.params.model_type))
  const showIdeogramLayout = generationMode === 'image' && imageWorkflow === 'generate'
    && selectedModel?.supports_image_edit_workspace && !hasImageReferences
  const editSubMode = useStore(s => s.editSubMode)
  const enhancePrompt = useStore(s => s.enhancePrompt)
  const setEnhanceOnGeneration = useStore(s => s.setEnhanceOnGeneration)
  const enhanceOnGeneration = useStore(shouldEnhanceOnGeneration)
  const promptTextareaRef = useAutoGrowingTextarea(prompt, !compact, enhanceOnGeneration)
  const enhanceOnGenerationDefault = useStore(s => s.enhanceOnGenerationDefault)
  const setEnhanceOnGenerationDefault = useStore(s => s.setEnhanceOnGenerationDefault)
  const canDeferEnhancement = useStore(canEnhanceOnGeneration)
  const isEnhancing = useStore(s => s.isEnhancing)
  const promptEnhanceError = useStore(s => s.promptEnhanceError)
  const draftHistoryId = useStore(s => s.params._prompt_enhancement?.draft_history_id)
  const durationSeconds = useStore(s => s.durationSeconds)
  const slidingWindowSeconds = useStore(s => s.slidingWindowSeconds)
  const slidingWindowOverlap = useStore(s => s.slidingWindowOverlap)
  const slidingWindowLocked = useStore(s => s.slidingWindowLocked)
  const modelOptions = useStore(s => s.modelOptions)
  const resolution = useStore(s => s.params.resolution)
  const modelType = useStore(s => s.params.model_type)
  const customSettings = useStore(s => s.params.custom_settings)
  const totalVramGb = useStore(s => s.systemStats?.gpu.vram_total_gb ?? 0)
  const imageMode = useStore(s => s.params.image_mode)
  const studioVideoWorkflow = useStore(s => s.studioVideoWorkflow)
  const h3CameraCoverage = useStore(s => s.params.minimax_h3_camera_coverage || 'auto')
  const h3FirstLastMultiWindow = useStore(s => s.params.minimax_h3_multi_window === true)
  const h3ReferenceSequenceEnabled = useStore(s => s.params.minimax_h3_reference_sequence === true)
  const h3NativeSequence = useStore(s => s.params.minimax_h3_sequence_continuity !== false)
  const ltxMultiWindow = useStore(s => s.params.ltx_multi_window === true)
  const h3WindowPlan = useStore(s => s.h3WindowPlan)
  const updateH3WindowPrompt = useStore(s => s.updateH3WindowPrompt)
  const activeH3JobPhase = useStore(s => {
    const job = s.jobs.find(item => (
      (item.status === 'queued' || item.status === 'running')
      && !!item.h3WindowPlan
    ))
    return job ? (job.phase || job.message || '') : ''
  })
  const activeH3JobPlanSignature = useStore(s => s.jobs.find(item => (
    (item.status === 'queued' || item.status === 'running')
    && !!item.h3WindowPlan
  ))?.h3WindowPlan?.signature || '')
  const [ttsMenuOpen, setTtsMenuOpen] = useState(false)
  const [enhanceMenuOpen, setEnhanceMenuOpen] = useState(false)
  const [enhanceAnchor, setEnhanceAnchor] = useState<HTMLDivElement | null>(null)
  const [closedWindowPlanSignature, setClosedWindowPlanSignature] = useState<string | null>(null)
  const menuRef = useRef<HTMLDivElement>(null)

  const isAudioOnly = modelOptions?.audio_only
  const voiceCount = useStore(s => s.ttsVoiceCount)
  const isMultiVoice = voiceCount >= 2
  // Does the active TTS model support multi-speaker output? Scenema, Kugel,
  // Qwen3-TTS, Index-TTS2 all do (max_voice_count >= 2 in their handlers).
  // Single-speaker-only engines leave it undefined; default 6 is the legacy
  // "any multi-speaker engine" assumption. Falling back to >1 keeps both
  // dialogue and monologue enhance available unless a model declares itself
  // single-speaker.
  const maxVoiceCount = ((modelOptions as { max_voice_count?: number } | null)?.max_voice_count) ?? 6
  const supportsDialogue = maxVoiceCount > 1
  // Main Sparkles button default: dialogue when the user has actually added
  // 2+ voice slots, monologue otherwise. The dropdown lets the user override
  // either way regardless of voice slot count.
  const defaultMode: 'dialogue' | 'monologue' = isMultiVoice ? 'dialogue' : 'monologue'
  const enhanceStatus = useEnhanceStatus(isEnhancing)
  const fps = modelOptions?.fps ?? 16
  const swDefaults = (modelOptions as Record<string, unknown> | null)?.sliding_window_defaults as Record<string, number> | undefined
  const extendedDuration = useStore(s => s.params.minimax_h3_extended_duration === true)
  const nativeMaximumFrames = h3MaximumFrames(modelOptions, extendedDuration)
  const isH3FirstLast = (
    String(modelOptions?.architecture || '').startsWith('minimax_h3')
    && modelOptions?.omni_reference !== true
  )
  const h3StoryboardTiming = isH3FirstLast && h3FirstLastMultiWindow
  const storyboardWindowDefaults = h3StoryboardTiming && extendedDuration && nativeMaximumFrames != null
    ? { ...swDefaults, window_max: nativeMaximumFrames }
    : swDefaults
  const windowFrames = h3StoryboardTiming
    ? normalizeSlidingWindowFrames(Math.round(slidingWindowSeconds * fps), storyboardWindowDefaults)
    : Math.max(1, Math.round(slidingWindowSeconds * fps))
  const overlapFrames = h3StoryboardTiming
    ? normalizeSlidingWindowOverlap(slidingWindowOverlap, swDefaults)
    : Math.max(0, Math.round(slidingWindowOverlap))
  const discardFrames = h3StoryboardTiming
    ? resolveH3StoryboardDiscardFrames(swDefaults, customSettings)
    : swDefaults?.discard_last_frames ?? 0
  const windowSeconds = windowFrames / fps
  const overlapSec = overlapFrames / fps
  const discardSec = discardFrames / fps
  const supportsSlidingWindows = modelOptions?.sliding_window === true
  const firstWindowSeconds = (
    studioVideoWorkflow === 'extend'
    && supportsSlidingWindows
  )
    ? continuationFirstWindowFrames(
        windowFrames,
        overlapFrames,
      ) / fps
    : windowSeconds
  const plannedDuration = durationWindowPlan(
    durationSeconds,
    windowSeconds,
    overlapSec,
    discardSec,
    firstWindowSeconds,
  )
  const isLtxSequence = modelOptions?.multi_window_sequence_controls === true
  const windowCount = supportsSlidingWindows
    && (!isH3FirstLast || h3FirstLastMultiWindow)
    && (!isLtxSequence || ltxMultiWindow)
    ? plannedDuration.windowCount
    : 1
  const usesWindows = generationMode === 'video' && supportsSlidingWindows && windowCount > 1 && imageMode !== 2
  const usesH3WindowPlanner = (
    usesWindows
    && modelOptions?.sliding_window_auto_prompt_pacing === true
  )
  const sequenceClipFrames = nativeMaximumFrames != null
    ? effectiveH3OmniSequenceFrames({
        policy: modelOptions?.omni_sequence_memory_policy,
        resolution,
        totalVramGb,
        minimumFrames: modelOptions?.frames_minimum ?? 124,
        maximumFrames: nativeMaximumFrames,
        frameStep: modelOptions?.frames_steps ?? 17,
        selectedFrames: Math.round(slidingWindowSeconds * fps),
        manualOverride: slidingWindowLocked,
      }).frames
    : null
  const h3SequenceEnabled = (
    generationMode === 'video'
    && modelOptions?.omni_reference === true
    && h3ReferenceSequenceEnabled
    && sequenceClipFrames != null
  )
  const h3SequenceTotalFrames = h3TimelineFrames(
    durationSeconds,
    fps,
    nativeMaximumFrames,
  )
  const h3SequenceNeedsMultiplePasses = (
    h3SequenceEnabled
    && sequenceClipFrames != null
    && h3SequenceTotalFrames > sequenceClipFrames
  )
  const usesH3ManualSequence = h3SequenceNeedsMultiplePasses && !h3WindowPlan
  const usesH3ManualFirstLast = (
    usesWindows
    && isH3FirstLast
    && h3FirstLastMultiWindow
    && !h3WindowPlan
  )
  const usesH3ManualPrompts = usesH3ManualSequence || usesH3ManualFirstLast
  const usesLtxManualPrompts = (
    usesWindows
    && isLtxSequence
    && ltxMultiWindow
  )
  const usesManualWindowPrompts = usesH3ManualPrompts || usesLtxManualPrompts
  const usesH3SequencePlanner = h3SequenceNeedsMultiplePasses
  const sequenceClipCount = h3SequenceEnabled && sequenceClipFrames
    ? h3OmniSequenceWindowCount({
        totalFrames: h3SequenceTotalFrames,
        windowFrames: sequenceClipFrames,
        overlapFrames: slidingWindowOverlap,
        nativeContinuation: h3NativeSequence,
    })
    : 1
  const manualPromptLineCount = prompt.split('\n').filter(line => line.trim()).length
  const manualPromptCount = (usesH3ManualFirstLast || usesLtxManualPrompts)
    ? windowCount
    : sequenceClipCount
  const manualPromptUnit = (usesH3ManualFirstLast || usesLtxManualPrompts)
    ? 'window'
    : (h3NativeSequence ? 'window' : 'clip')
  const usesH3Plan = usesH3WindowPlanner || usesH3SequencePlanner
  const expectedPlanCount = usesH3SequencePlanner ? sequenceClipCount : windowCount
  const expectedWindowFrames = usesH3SequencePlanner
    ? Math.max(1, Number(sequenceClipFrames || 1))
    : windowFrames
  const plannedWindowFrames = h3WindowPlan?.effective_window_frames
    ?? h3WindowPlan?.window_frames
  const h3FramesPlanIsStale = !!h3WindowPlan
    && isH3FirstLast
    && studioVideoWorkflow === 'frames'
    && h3WindowPlan.plan_kind !== 'reference_sequence'
    && (
      !usesH3WindowPlanner
      || !h3FirstLastMultiWindow
      || !h3SlidingWindowPlanMatchesTiming(h3WindowPlan, {
        sourcePrompt: prompt,
        modelType,
        resolution,
        totalFrames: Math.max(1, Math.round(durationSeconds * fps)),
        windowFrames,
        overlapFrames,
        discardFrames,
        cameraCoverage: h3CameraCoverage,
      })
    )
  const h3PlanIsStale = !!h3WindowPlan && (
    h3WindowPlan.source_prompt.trim() !== prompt.trim()
    || h3WindowPlan.window_count !== expectedPlanCount
    || h3WindowPlan.total_frames !== Math.max(1, Math.round(durationSeconds * fps))
    || plannedWindowFrames !== expectedWindowFrames
    || (h3WindowPlan.camera_coverage || 'auto') !== h3CameraCoverage
    || (usesH3SequencePlanner
      ? h3WindowPlan.plan_kind !== 'reference_sequence'
      : h3WindowPlan.plan_kind === 'reference_sequence')
    || (usesH3SequencePlanner
      && !!h3WindowPlan.native_continuation !== h3NativeSequence)
    || (usesH3SequencePlanner
      && h3NativeSequence
      && Number(h3WindowPlan.overlap_frames || 0) !== slidingWindowOverlap)
    || h3FramesPlanIsStale
  )
  const matchingActiveH3Phase = (
    h3WindowPlan?.signature === activeH3JobPlanSignature
      ? activeH3JobPhase
      : ''
  )
  const activeWindowMatch = matchingActiveH3Phase.match(/(?:Sliding Window|Clip)\s+(\d+)\/(\d+)/i)
  const activeH3Window = activeWindowMatch ? Number(activeWindowMatch[1]) : null
  const modePlaceholder = isImageEdit ? 'Describe what to change and what to keep…'
    : generationMode === 'avatar' && editSubMode === 'recast'
    ? 'Describe the finished video and replacement characters...'
    : generationMode === 'avatar' && editSubMode === 'restyle'
      ? 'Describe the finished video...'
      : generationMode === 'avatar' && editSubMode === 'outpaint'
        ? 'Describe the expanded scene...'
        : generationMode === 'avatar' && editSubMode === 'retake'
          ? 'Describe the replacement performance...'
          : generationMode === 'avatar' && editSubMode === 'edit_anything'
            ? 'Describe the change you want...'
      : (placeholders[generationMode] || 'Describe your content...')

  // Close TTS menu on outside click
  useEffect(() => {
    if (!ttsMenuOpen) return
    const handler = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setTtsMenuOpen(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [ttsMenuOpen])

  // A newly planned storyboard opens automatically. Store only the signature
  // the user explicitly closed so a replacement plan opens without a state-
  // synchronization effect or an extra render.
  const windowPlanOpen = Boolean(
    usesH3Plan
    && h3WindowPlan?.signature
    && closedWindowPlanSignature !== h3WindowPlan.signature
  )

  // The dock grows with its text; the expanded editor keeps the complete source
  // and editable window plan without mounting a second prompt instance.
  return (
    <div className="relative flex grow shrink-0 basis-auto flex-col">
      {generationMode === 'image' && selectedModel?.supports_image_edit_workspace && selectedModel.is_downloaded === false && (
        <div className="flex flex-wrap items-center gap-x-2 border-b border-border px-3 py-2 text-xs text-text-secondary">
          <span>
            <a className="text-accent-blue hover:underline" href="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8"
              target="_blank" rel="noreferrer">Grant access</a> on Hugging Face, then choose Generate or Apply Edit to download on first use.
            {' '}Maestro uses your existing Hugging Face sign-in from <strong>Pinokio Settings → Logins</strong>.
          </span>
        </div>
      )}
      {/* Enhance status indicator */}
      {isEnhancing && enhanceStatus.phase !== 'idle' && (
        <div className="flex items-center gap-1.5 px-2 py-1 text-[10px] text-text-muted bg-bg-tertiary/80 rounded-t-lg border border-b-0 border-border">
          {enhanceStatus.phase === 'loading' ? (
            <>
              <Loader2 size={10} className="text-text-muted animate-spin" />
              <span>Loading LLM...</span>
            </>
          ) : enhanceStatus.phase === 'thinking' ? (
            <>
              <Brain size={10} className="text-chip-purple animate-pulse" />
              <span>Thinking...</span>
            </>
          ) : (
            <>
              <PenLine size={10} className="text-accent-blue animate-pulse" />
              <span>Writing...</span>
            </>
          )}
        </div>
      )}
      {!isEnhancing && promptEnhanceError && (
        <div
          role="alert"
          className="mb-1.5 rounded-lg border border-indicator-error/40 bg-indicator-error/10 px-2.5 py-1.5 text-[10px] text-indicator-error"
        >
          {promptEnhanceError}
        </div>
      )}
      {!isEnhancing && draftHistoryId && <LoadWriterDraftHistory key={draftHistoryId}
        load={() => fetchWriterDrafts('interactive', draftHistoryId)}/>}
      {(usesH3Plan || h3FramesPlanIsStale) && h3WindowPlan && (
        <div className="mb-1.5">
          <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg border border-border bg-bg-tertiary/70">
            <button
              type="button"
              onClick={() => compact ? composer?.expand() : setClosedWindowPlanSignature(current => (
                current === h3WindowPlan?.signature ? null : (h3WindowPlan?.signature ?? null)
              ))}
              className="flex-1 min-w-0 flex items-center gap-1.5 text-left"
              title="Review the complete Context-IR prompt assigned to each H3 continuation window."
            >
              {windowPlanOpen ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
              <span className="text-[10px] font-medium text-text-secondary truncate">
                Exact H3 prompts · {h3WindowPlan.window_count} {usesH3SequencePlanner && !h3NativeSequence ? 'clips' : 'windows'}
              </span>
              {h3PlanIsStale && (
                <span className="text-[9px] text-amber-400">Needs update</span>
              )}
              {h3WindowPlan.planning_warnings?.length ? (
                <span className="shrink-0 text-[9px] text-indicator-warning">Review needed</span>
              ) : (h3WindowPlan.planned_by === 'deterministic_fallback' || h3WindowPlan.planned_by === 'hybrid_repair') && (
                <span className="text-[9px] text-amber-400">
                  {h3WindowPlan.planned_by === 'hybrid_repair' ? 'Repaired' : 'Fallback'}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => enhancePrompt(undefined, h3WindowPlan.planning_style || 'adaptive')}
              disabled={isEnhancing}
              title="Create a new draft for all windows. This replaces the current prompts."
              className="p-1 text-text-muted hover:text-accent-blue disabled:opacity-50"
            >
              <RefreshCw size={11} className={isEnhancing ? 'animate-spin' : ''} />
            </button>
          </div>
          {!!h3WindowPlan.planning_warnings?.length && (
            <div
              role="alert"
              className="mt-1.5 rounded-lg border border-indicator-warning/35 bg-indicator-warning/10 px-2.5 py-2 text-[10px] leading-relaxed text-text-secondary"
            >
              <div className="font-medium">Review this AI draft before generating</div>
              {h3WindowPlan.planning_warnings.map((warning, index) => (
                <div key={`${index}-${warning}`} className="mt-0.5">
                  {warning}
                </div>
              ))}
              {!!h3WindowPlan.planning_diagnostics?.length && (
                <details className="mt-1 text-text-muted">
                  <summary className="cursor-pointer select-none">Why repair was needed</summary>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4">
                    {h3WindowPlan.planning_diagnostics.map((diagnostic, index) => (
                      <li key={`${index}-${diagnostic}`}>{diagnostic}</li>
                    ))}
                  </ul>
                </details>
              )}
              <div className="mt-1 text-text-muted">
                Generate uses all {h3WindowPlan.window_count} {usesH3SequencePlanner && !h3NativeSequence ? 'clips' : 'windows'} shown below, including flagged drafts. You can edit them before generating.
              </div>
              {!!h3WindowPlan.retryable_windows?.length && !h3PlanIsStale && <div className="mt-2">
                <button type="button" disabled={isEnhancing}
                  onClick={() => void enhancePrompt(undefined, h3WindowPlan.planning_style || 'adaptive', true)}
                  className="rounded-md border border-border px-2 py-1.5 text-text-primary hover:bg-bg-hover disabled:opacity-50">
                  Retry {h3WindowPlan.retryable_windows.length === 1 ? `window ${h3WindowPlan.retryable_windows[0]}` : 'flagged windows'}
                </button>
                <p className="mt-1 text-text-muted">Keeps the other prompts and story schedule. Updates this draft without starting generation.</p>
              </div>}
            </div>
          )}
          {!compact && !!h3WindowPlan.planning_notes?.length && (
            <div
              role="status"
              className="mt-1.5 rounded-lg border border-border bg-bg-tertiary/70 px-2.5 py-2 text-[10px] leading-relaxed text-text-muted"
            >
              <div className="font-medium text-text-secondary">H3 timing note</div>
              {h3WindowPlan.planning_notes.map((note, index) => (
                <div key={`${index}-${note}`} className="mt-0.5">
                  {note}
                </div>
              ))}
            </div>
          )}
          {!compact && windowPlanOpen && (
            <div className="mt-2 space-y-3">
              {h3WindowPlan.windows.map((window, index) => (
                <div
                  key={`${window.index}-${window.start_frame}`}
                  className="space-y-1"
                >
                  <div className={`flex items-center justify-between text-[9px] ${
                    activeH3Window === window.index ? 'text-accent-blue' : 'text-text-muted'
                  }`}>
                    <span>
                      {usesH3SequencePlanner && !h3NativeSequence ? 'Clip' : 'Window'} {window.index}: {window.title || `Beat ${window.index}`}
                      {activeH3Window === window.index ? ' · Generating now' : ''}
                    </span>
                    <span>
                      {window.start_seconds.toFixed(1)}–{window.end_seconds.toFixed(1)}s
                      {usesH3WindowPlanner && ` · ~${estimateH3TextTokens(window.prompt)} tokens`}
                    </span>
                  </div>
                  <H3WindowPromptTextarea
                    value={window.prompt}
                    onChange={value => updateH3WindowPrompt(index, value)}
                    readOnly={!!matchingActiveH3Phase}
                    title={matchingActiveH3Phase
                      ? 'This is the exact prompt already submitted for the active generation.'
                      : 'Edit this exact window prompt before the next generation.'}
                    active={activeH3Window === window.index}
                  />
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      {usesManualWindowPrompts && (
        <div className="mb-1.5 flex items-center justify-between gap-2 text-[10px] text-text-muted">
          <span>One line per {manualPromptUnit}, or press Enhance</span>
          <span className={manualPromptLineCount === manualPromptCount ? 'text-text-secondary' : 'text-amber-400'}>
            {manualPromptLineCount}/{manualPromptCount} prompts
          </span>
        </div>
      )}
      <div data-enhancement-enabled={enhanceOnGeneration || undefined} className={compact ? 'studio-prompt-field relative min-h-[120px] grow shrink-0 basis-auto' : 'relative mt-auto'}>
        {compact && (
          <div data-prompt-mirror aria-hidden="true" className="studio-prompt-mirror invisible select-none whitespace-pre-wrap break-words border border-transparent px-3 py-2 text-base md:text-sm">{prompt + ' '}</div>
        )}
        <textarea
          ref={promptTextareaRef}
          aria-label="Generation prompt"
          rows={1}
          value={prompt}
          onChange={e => setParam('prompt', e.target.value)}
          placeholder={usesManualWindowPrompts
            ? `Line 1 = ${manualPromptUnit} 1, line 2 = ${manualPromptUnit} 2... (${manualPromptCount} total)`
            : usesH3Plan
            ? `Describe your complete video, then press Enhance to plan ${expectedPlanCount} H3 ${usesH3SequencePlanner ? 'reference clips' : 'windows'}.`
            : usesWindows
              ? (isLtxSequence
                  ? `Describe your complete video, then press Enhance to plan ${windowCount} LTX windows.`
                  : `Line 1 = window 1, line 2 = window 2... (${windowCount} windows)`)
            : studioVideoWorkflow === 'avatar' && generationMode === 'video'
              ? 'Describe the people, setting and motion. Voice audio supplies their speech.'
              : modePlaceholder}
          className={`studio-prompt-textarea block w-full resize-none px-3 py-2 text-base md:text-sm text-text-primary placeholder:text-text-muted focus:outline-none transition-colors ${compact ? 'min-h-[72px] bg-transparent border border-transparent rounded-lg focus:border-border-light' : `${composer?.expanded ? 'min-h-[260px]' : 'min-h-[104px]'} bg-bg-tertiary border border-border rounded-xl focus:border-accent-blue`}`}
        />
        {enhanceOnGeneration && <EnhancementBadge onRemove={() => setEnhanceOnGeneration(false)} />}
        {/* One portal keeps conditional helpers before the existing enhancer after model switches. */}
        <ComposerToolbarItem><div className={`${composer ? 'relative' : 'absolute right-2 bottom-2'} flex items-center justify-end gap-2`}>
        {generationMode === 'image' && modelType.startsWith('flux3') && <Flux3PromptHelper />}
        {generationMode === 'image' && modelOptions?.moss_image_prompt_helper && <MossImagePromptHelper />}
        {showIdeogramLayout && <Ideogram46Layout prompt={prompt} resolution={resolution} onApply={caption => setParam('prompt', caption)} />}
        {isAudioOnly ? (
          /* TTS: mode-aware split button. Main button uses default mode based
             on voice-slot count; dropdown exposes both Speech and Dialogue
             explicitly so the user can override regardless of voice count.
             Previously the dropdown labels switched with isMultiVoice, leaving
             no way to enhance into dialogue format without first adding voice
             slots — bad UX trap especially with audio_mode_from_voice_count
             models like Scenema where the user may want a generated-voice
             dialogue script as a starting point. */
          <div ref={menuRef} className="relative">
            <div className="flex items-center">
              <button
                onClick={() => enhancePrompt(defaultMode)}
                disabled={isEnhancing || !prompt.trim()}
                title={isMultiVoice
                  ? `Write ${voiceCount}-person dialogue (use dropdown to switch to speech)`
                  : 'Write a speech (use dropdown to switch to dialogue)'}
                className="p-1.5 rounded-l-md text-text-muted hover:text-accent-blue hover:bg-bg-hover transition-colors disabled:opacity-50"
              >
                {isEnhancing ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />}
              </button>
              <button
                onClick={() => setTtsMenuOpen(!ttsMenuOpen)}
                disabled={isEnhancing || !prompt.trim()}
                aria-label="Speech enhancement options"
                aria-expanded={ttsMenuOpen}
                className="p-1.5 rounded-r-md text-text-muted hover:text-accent-blue hover:bg-bg-hover transition-colors disabled:opacity-50 border-l border-border"
              >
                <ChevronUp size={10} />
              </button>
            </div>
            {ttsMenuOpen && (
              <div className="absolute bottom-full mb-1 right-0 bg-bg-secondary border border-border rounded-lg shadow-lg overflow-hidden min-w-[220px] z-50">
                <button
                  onClick={() => { setTtsMenuOpen(false); enhancePrompt('monologue') }}
                  className="w-full text-left px-3 py-2 text-[11px] text-text-secondary hover:bg-bg-hover transition-colors"
                >
                  Write Speech
                  <span className="block text-[9px] text-text-muted">Single speaker, with thinking</span>
                </button>
                <button
                  onClick={() => { setTtsMenuOpen(false); enhancePrompt('monologue_fast') }}
                  className="w-full text-left px-3 py-2 text-[11px] text-text-secondary hover:bg-bg-hover transition-colors border-t border-border"
                >
                  Write Speech
                  <span className="block text-[9px] text-text-muted">Single speaker, faster</span>
                </button>
                {supportsDialogue && (
                  <>
                    <button
                      onClick={() => { setTtsMenuOpen(false); enhancePrompt('dialogue') }}
                      className="w-full text-left px-3 py-2 text-[11px] text-text-secondary hover:bg-bg-hover transition-colors border-t border-border"
                    >
                      {voiceCount >= 2 ? `Write ${voiceCount}-Person Dialogue` : 'Write Dialogue (2 speakers)'}
                      <span className="block text-[9px] text-text-muted">With thinking — more creative</span>
                    </button>
                    <button
                      onClick={() => { setTtsMenuOpen(false); enhancePrompt('dialogue_fast') }}
                      className="w-full text-left px-3 py-2 text-[11px] text-text-secondary hover:bg-bg-hover transition-colors border-t border-border"
                    >
                      {voiceCount >= 2 ? `Write ${voiceCount}-Person Dialogue` : 'Write Dialogue (2 speakers)'}
                      <span className="block text-[9px] text-text-muted">No thinking — faster</span>
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
        ) : (
          <div ref={setEnhanceAnchor} className="relative flex items-center">
            <button type="button" onClick={() => enhancePrompt()}
              disabled={isEnhancing || !prompt.trim()} aria-label="Enhance prompt" title="Enhance now — preserve your requirements and develop your idea"
              className="min-h-8 rounded-l-md p-2 text-text-muted hover:text-accent-blue hover:bg-bg-hover disabled:opacity-40">
              {isEnhancing ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />}
            </button>
            <button type="button" onClick={() => setEnhanceMenuOpen(value => !value)} disabled={isEnhancing}
              aria-label="Prompt enhancement options" aria-haspopup="menu" aria-expanded={enhanceMenuOpen}
              className="min-h-8 rounded-r-md border-l border-border px-1.5 text-text-muted hover:text-accent-blue hover:bg-bg-hover disabled:opacity-40"><ChevronUp size={12}/></button>
            <SidebarMenu open={enhanceMenuOpen} anchor={enhanceAnchor} label="Enhance prompt" onClose={() => setEnhanceMenuOpen(false)} width={240}>
              <button type="button" role="menuitem" disabled={isEnhancing || !prompt.trim()} onClick={() => { setEnhanceMenuOpen(false); void enhancePrompt() }}
                className="flex min-h-11 w-full items-center rounded-lg px-3 text-left text-xs text-text-secondary hover:bg-bg-hover disabled:opacity-40">Enhance now</button>
              {canDeferEnhancement && <button type="button" role="menuitemcheckbox" aria-checked={enhanceOnGeneration}
                onClick={() => { setEnhanceOnGeneration(!enhanceOnGeneration); setEnhanceMenuOpen(false) }}
                className="flex min-h-11 w-full items-center justify-between gap-2 rounded-lg px-3 text-left text-xs text-text-secondary hover:bg-bg-hover">
                Enhance on generation<Check size={14} aria-hidden="true" className={enhanceOnGeneration ? 'text-accent-blue' : 'invisible'}/>
              </button>}
              {canDeferEnhancement && !isImageEdit && <button type="button" role="menuitemcheckbox" aria-label="Use by default" aria-checked={enhanceOnGenerationDefault}
                onClick={() => setEnhanceOnGenerationDefault(!enhanceOnGenerationDefault)}
                className="flex min-h-11 w-full items-start gap-2 rounded-lg border-t border-border px-3 py-2.5 text-left text-xs text-text-secondary hover:bg-bg-hover">
                <span aria-hidden="true" className={`mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded border ${enhanceOnGenerationDefault ? 'border-accent-blue bg-accent-blue text-white' : 'border-text-muted'}`}>
                  {enhanceOnGenerationDefault && <Check size={12}/>}
                </span>
                <span>Use by default<span className="mt-1 block text-[10px] leading-relaxed text-text-muted">Automatically enhance new jobs before generation.</span></span>
              </button>}
            </SidebarMenu>
          </div>
        )}</div></ComposerToolbarItem>
      </div>
    </div>
  )
}
