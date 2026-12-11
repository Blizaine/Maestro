import { useState, useEffect, useMemo, useCallback } from 'react'
import { ArrowLeft, Download, Tag, Loader2, Check, ExternalLink, KeyRound, Boxes, AlertTriangle } from 'lucide-react'
import DOMPurify from 'dompurify'
import { useStore } from '../../stores/useStore'
import { fetchLoraDirectories, fetchCheckpointArchitectures, inspectH3Checkpoint } from '../../api/client'
import type { CheckpointArchitecture, H3CheckpointInspection } from '../../api/client'
import type { CivitAIModel, CivitAIModelVersion, CivitAIFile, CivitAIDownload } from '../../types'
import { formatBytes } from '../../lib/format'

interface Props {
  model: CivitAIModel
  onBack: () => void
  // 'checkpoint' imports a full model (registers a finetune variant); 'lora'
  // (default) is the original adapter-download flow.
  kind?: 'lora' | 'checkpoint'
  compatibleBases?: string[]
  contextModel?: string
  contextArchitecture?: string
  contextLoraBases?: string[]
  filterBases?: string
}

export function ModelDetail({ model, onBack, kind = 'lora', compatibleBases, contextModel, contextArchitecture, contextLoraBases, filterBases }: Props) {
  const isCheckpoint = kind === 'checkpoint'
  const startDownload = useStore(s => s.startCivitAIDownload)
  const downloads = useStore(s => s.civitDownloads)
  // API-key gate. Downloads still attempt without a key (some public
  // LoRAs work fine), but we warn for the much larger set that won't
  // — and we point the user at the right place to fix it.
  const civitaiKeySet = !!useStore(s => s.servicesConfig?.civitai_api_key_set)
  const setLoraBrowserOpen = useStore(s => s.setLoraBrowserOpen)
  const setSettingsOpen = useStore(s => s.setSettingsOpen)
  const setSettingsTab = useStore(s => s.setSettingsTab)
  const goToCivitaiKeySettings = useCallback(() => {
    setLoraBrowserOpen(false)
    setSettingsTab('integrations')
    setSettingsOpen(true)
  }, [setLoraBrowserOpen, setSettingsTab, setSettingsOpen])

  const allVersions = model.modelVersions || []
  const versions = compatibleBases
    ? allVersions.filter(version => compatibleBases.some(base => base.toLowerCase() === version.baseModel?.toLowerCase()))
    : allVersions
  const [selectedVersionIdx, setSelectedVersionIdx] = useState(() => {
    const selectedBases = (filterBases || '').split(',')
    return Math.max(0, versions.findIndex(version => selectedBases.includes(version.baseModel)))
  })
  const version: CivitAIModelVersion | undefined = versions[selectedVersionIdx]
  const files = version?.files || []
  const fileIsInstallable = (candidate: CivitAIFile) => {
    if (candidate.type && candidate.type !== 'Model') return false
    if (version?.baseModel === 'YuE2' && !isCheckpoint) return /\.zip$/i.test(candidate.name)
    if (/\.(safetensors|sft)$/i.test(candidate.name)) return true
    if (!isCheckpoint && version?.baseModel !== 'ACE Audio' && /\.zip$/i.test(candidate.name)) return true
    return isCheckpoint && /^minimax h3$/i.test(version?.baseModel?.trim() || '') && /\.gguf$/i.test(candidate.name)
  }
  const [selectedFileIdx, setSelectedFileIdx] = useState<number | null>(null)
  const file: CivitAIFile | undefined = files[selectedFileIdx ?? Math.max(0, files.findIndex(fileIsInstallable))]
  const fileSupported = !!file && fileIsInstallable(file)

  const images = version?.images || []
  // CivitAI descriptions are user-supplied HTML — sanitize before rendering.
  // FORBID_ATTR strips inline styles/colors: CivitAI authors style text for a dark site and their inline colors break on light themes.
  const sanitizedDescription = useMemo(
    () => (model.description ? DOMPurify.sanitize(model.description, { USE_PROFILES: { html: true }, FORBID_ATTR: ['style', 'color', 'bgcolor', 'background'] }) : ''),
    [model.description]
  )
  const trainedWords = version?.trainedWords || []
  const localArch = version?.localArch

  // Load available LoRA directories for target selection
  const browserDefaultDir = useStore(s => s.loraBrowserDefaultDir)
  const [loraDirs, setLoraDirs] = useState<string[]>([])
  const [targetDirOverride, setTargetDirOverride] = useState('')
  // The selected version's architecture takes priority over the search filter.
  // Only an explicit folder selection should override known model metadata.
  const adapterTargets = version?.adapterTargets
  const [adapterChoice, setAdapterChoice] = useState('')
  const adapterArchitecture = adapterChoice || (
    adapterTargets?.length === 1 ? adapterTargets[0].architecture :
      adapterTargets?.find(target => target.architecture === contextArchitecture)?.architecture || localArch || ''
  )
  const adapterTarget = adapterTargets?.find(target => target.architecture === adapterArchitecture)
  const [usingAsset, setUsingAsset] = useState(false)
  const openAssetInStudio = useStore(state => state.useCivitAIAssetInStudio)
  const autoTargetDir = adapterArchitecture || adapterTargets ? '' : browserDefaultDir || ''
  const manualAllowed = adapterTargets == null || (adapterTargets.length === 0 && !compatibleBases)
  const requiresAdapterChoice = !!adapterTargets?.length && !adapterArchitecture
  const adapterReady = !requiresAdapterChoice && (adapterTargets?.length !== 0 || !!targetDirOverride)
  useEffect(() => {
    fetchLoraDirectories().then(r => setLoraDirs(r.directories)).catch(() => {})
  }, [])

  // A retry creates another record with the same filename. Prefer the newest
  // one so an older failed/completed row cannot mask the current attempt.
  const activeDownload = useMemo(() => {
    if (!file) return undefined
    return downloads.reduce<CivitAIDownload | undefined>((newest, candidate) => {
      if (candidate.source_model_id != null && candidate.source_model_id !== model.id) return newest
      if (candidate.source_version_id != null && candidate.source_version_id !== version?.id) return newest
      if (candidate.filename !== file.name && candidate.source_filename !== file.name) return newest
      if (!newest) return candidate
      const newestStarted = Number(newest.started_at) || 0
      const candidateStarted = Number(candidate.started_at) || 0
      return candidateStarted >= newestStarted ? candidate : newest
    }, undefined)
  }, [downloads, file, model.id, version?.id])

  // ── Checkpoint import: target-architecture picker ──────────────────
  // For checkpoints we don't pick a loras directory — we pick which supported
  // base architecture to register the full model under.
  const baseModel = version?.baseModel || ''
  const isH3Checkpoint = isCheckpoint && baseModel.trim().toLowerCase() === 'minimax h3'
  const [h3SamplingProfile, setH3SamplingProfile] = useState('auto')
  const [h3NativeWorkflow, setH3NativeWorkflow] = useState('auto')
  const [h3QkvLayout, setH3QkvLayout] = useState('auto')
  const [h3Inspection, setH3Inspection] = useState<H3CheckpointInspection | null>(null)
  const [inspectionRetry, setInspectionRetry] = useState(0)
  const [downloadError, setDownloadError] = useState<string | null>(null)
  const [downloadStarting, setDownloadStarting] = useState(false)
  useEffect(() => {
    setH3SamplingProfile('auto')
    setH3NativeWorkflow('auto')
    setH3QkvLayout('auto')
    setDownloadError(null)
    if (!isH3Checkpoint) return
    const choices = version?.files || []
    const supportedFile = choices.findIndex(candidate =>
      /\.gguf$/i.test(candidate.name) || (/\.(safetensors|sft)$/i.test(candidate.name) && ['int4', 'w4a8', 'int8', 'bf16', 'fp16', 'fp8'].includes(candidate.metadata?.fp?.toLowerCase() || ''))
    )
    setSelectedFileIdx(supportedFile >= 0 ? supportedFile : null)
  }, [isH3Checkpoint, version])
  useEffect(() => { setH3QkvLayout('auto') }, [model.id, version?.id, file?.id])
  const [architectures, setArchitectures] = useState<CheckpointArchitecture[]>([])
  const [targetArchitecture, setTargetArchitecture] = useState('')
  const [checkpointSupportReason, setCheckpointSupportReason] = useState<string | null>(null)
  const [checkpointArchitectureLoading, setCheckpointArchitectureLoading] = useState(false)
  useEffect(() => {
    if (!isCheckpoint) {
      setArchitectures([])
      setTargetArchitecture('')
      setCheckpointSupportReason(null)
      setCheckpointArchitectureLoading(false)
      return
    }
    let cancelled = false
    // Clear the previous version's selection immediately. Retaining a stale
    // architecture here could register a newly-selected Flux 1 or SDXL file
    // against the prior Flux 2 pipeline before this request finishes.
    setArchitectures([])
    setTargetArchitecture('')
    setCheckpointSupportReason(null)
    setH3Inspection(null)
    setCheckpointArchitectureLoading(true)
    const inspection = isH3Checkpoint && version && file
      ? inspectH3Checkpoint({ model_id: model.id, version_id: version.id, file_id: file.id,
          h3_sampling_profile: h3SamplingProfile, h3_native_workflow: h3NativeWorkflow, h3_qkv_layout: h3QkvLayout })
          .then(result => {
            if (!cancelled) setH3Inspection(result)
            return { ...result, unsupported_reason: result.reason }
          })
      : fetchCheckpointArchitectures(baseModel)
    inspection
      .then(r => {
        if (cancelled) return
        setArchitectures(r.architectures)
        const suggested = r.architectures.find(target => target.architecture === r.suggested_architecture)
        setTargetArchitecture(r.architectures.length === 1
          ? r.architectures[0].target_id || r.architectures[0].architecture
          : suggested?.target_id || suggested?.architecture || '')
        setCheckpointSupportReason(r.supported ? null : r.unsupported_reason)
      })
      .catch((error: unknown) => {
        if (cancelled) return
        setCheckpointSupportReason(error instanceof Error ? error.message : 'Could not verify checkpoint compatibility. Try again after updating or restarting Maestro.')
      })
      .finally(() => {
        if (!cancelled) setCheckpointArchitectureLoading(false)
      })
    return () => { cancelled = true }
  }, [isCheckpoint, baseModel, isH3Checkpoint, model.id, version, file, h3SamplingProfile, h3NativeWorkflow, h3QkvLayout, inspectionRetry])

  // Group architectures by family for an <optgroup> picker.
  const groupedArchs = useMemo(() => {
    const groups: Record<string, CheckpointArchitecture[]> = {}
    for (const a of architectures) (groups[a.family || 'other'] ||= []).push(a)
    return groups
  }, [architectures])

  // Ask-per-download int8 (Phase 2): default ON for large checkpoints (a bf16
  // 22B is huge), OFF for small ones. mmgp quantizes at load, so one bf16 file
  // runs at ~int8 VRAM with no pre-quantized file.
  const fileBytes = (file?.sizeKB || 0) * 1024
  const LARGE_CKPT_BYTES = 12 * 1024 * 1024 * 1024 // 12 GB
  const [autoQuantize, setAutoQuantize] = useState(false)
  const selectedTarget = architectures.find(target => (target.target_id || target.architecture) === targetArchitecture)
  const canAutoQuantize = selectedTarget?.allow_auto_quantize !== false && (
    !isH3Checkpoint || ['bf16', 'fp16'].includes(file?.metadata?.fp?.toLowerCase() || '')
  )
  useEffect(() => {
    setAutoQuantize(isCheckpoint && canAutoQuantize && fileBytes > LARGE_CKPT_BYTES)
  }, [isCheckpoint, canAutoQuantize, file, fileBytes, LARGE_CKPT_BYTES])

  const handleDownload = async () => {
    if (!file || !version || !fileSupported) return
    if (isCheckpoint ? (checkpointArchitectureLoading || checkpointSupportReason || !selectedTarget) : !adapterReady) return

    // Extract example prompts from image metadata
    const examplePrompts: string[] = []
    for (const img of images) {
      const meta = (img as unknown as Record<string, unknown>).meta as Record<string, unknown> | undefined
      if (meta?.prompt && typeof meta.prompt === 'string') {
        examplePrompts.push(meta.prompt)
      }
    }

    // Strip HTML tags from descriptions
    const stripHtml = (html: string) => html.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim()

    const common = {
      download_url: file.downloadUrl,
      filename: file.name,
      model_id: model.id,
      version_id: version.id,
      file_id: file.id,
      trained_words: trainedWords,
      model_name: model.name,
      images: images.slice(0, 4).map(img => ({ url: img.url })),
      description: stripHtml(model.description || ''),
      version_description: stripHtml(version.description || ''),
      version_name: version.name || undefined,
      base_model: version.baseModel || '',
      example_prompts: examplePrompts.slice(0, 5),
      tags: model.tags || [],
      nsfw: model.nsfw || false,
      // Version release date — persisted in the sidecar so My LoRAs can
      // sort by newest release.
      published_at: version.publishedAt || undefined,
    }
    setDownloadStarting(true)
    setDownloadError(null)
    try {
      if (isCheckpoint && selectedTarget) {
        await startDownload({ ...common, target_arch: '', kind: 'checkpoint',
          target_architecture: selectedTarget.architecture, target_id: selectedTarget.target_id,
          auto_quantize: canAutoQuantize && autoQuantize, ...(isH3Checkpoint ? { h3_sampling_profile: h3SamplingProfile, h3_native_workflow: h3NativeWorkflow, h3_qkv_layout: h3QkvLayout } : {}) })
      } else {
        await startDownload({ ...common, target_arch: adapterArchitecture, target_dir_name: targetDirOverride || autoTargetDir || undefined })
      }
    } catch (error) {
      setDownloadError(error instanceof Error ? error.message : 'Could not start the download.')
    } finally {
      setDownloadStarting(false)
    }
  }

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center gap-2 px-4 py-3 border-b border-border shrink-0">
        <button
          onClick={onBack}
          className="p-1.5 rounded-lg hover:bg-bg-hover text-text-secondary hover:text-text-primary transition-colors"
        >
          <ArrowLeft size={16} />
        </button>
        <div className="flex-1 min-w-0">
          <h2 className="text-sm font-semibold text-text-primary truncate">{model.name}</h2>
          <div className="text-[10px] text-text-muted">
            by {model.creator?.username || 'Unknown'}
            {model.type && <span className="ml-1.5 text-accent-blue">{model.type}</span>}
          </div>
        </div>
        <a
          href={`https://civitai.com/models/${model.id}`}
          target="_blank"
          rel="noopener noreferrer"
          className="p-1.5 rounded-lg hover:bg-bg-hover text-text-muted hover:text-text-primary transition-colors"
          title="Open on CivitAI"
        >
          <ExternalLink size={14} />
        </a>
      </div>

      <div className="flex-1 overflow-y-auto">
        {/* Image gallery */}
        {images.length > 0 && (
          <div className="flex gap-2 overflow-x-auto p-4 pb-2">
            {images.map((img, i) => (
              <div key={i} className="shrink-0 w-40 aspect-[3/4] rounded-lg overflow-hidden border border-border bg-bg-active">
                {img.type === 'video' ? (
                  <video src={img.url} className="w-full h-full object-cover" muted loop autoPlay playsInline />
                ) : (
                  <img src={img.url} alt="" className="w-full h-full object-cover" loading="lazy" referrerPolicy="no-referrer" />
                )}
              </div>
            ))}
          </div>
        )}

        <div className="px-4 py-3 space-y-4">
          {/* Version selector */}
          {versions.length > 1 && (
            <div>
              <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1 block">Version</label>
              <select
                value={selectedVersionIdx}
                onChange={event => {
                  setSelectedVersionIdx(Number(event.target.value))
                  setSelectedFileIdx(null)
                  setTargetDirOverride('')
                  setAdapterChoice('')
                  setDownloadError(null)
                }}
                className="w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
              >
                {versions.map((v, i) => (
                  <option key={v.id} value={i}>
                    {v.name} ({v.baseModel})
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* File selector */}
          {files.length > 1 && (
            <div>
              <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1 block">File</label>
              <select
                value={file ? files.indexOf(file) : 0}
                onChange={e => setSelectedFileIdx(Number(e.target.value))}
                className="w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
              >
                {files.map((f, i) => (
                  <option key={f.id} value={i}>
                    {f.name} ({formatBytes(f.sizeKB * 1024)})
                    {f.metadata?.fp ? ` - ${f.metadata.fp}` : ''}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Info badges */}
          <div className="flex flex-wrap gap-2">
            {version && (
              <span className="text-[10px] px-2 py-1 rounded bg-bg-active text-text-secondary">
                {version.baseModel}
              </span>
            )}
            {!isCheckpoint && adapterArchitecture && (
              <span className="text-[10px] px-2 py-1 rounded bg-accent-blue/10 text-accent-blue">
                {adapterTarget?.name || adapterArchitecture}
              </span>
            )}
            {!isCheckpoint && adapterTargets?.length === 0 && version && (
              <span className="text-[10px] px-2 py-1 rounded bg-amber-500/10 text-indicator-warning">
                No verified Studio model
              </span>
            )}
            {fileSupported && file && (
              <span className="text-[10px] px-2 py-1 rounded bg-bg-active text-text-secondary">
                {/\.gguf$/i.test(file.name) ? 'GGUF' : /\.zip$/i.test(file.name) ? baseModel === 'YuE2' ? 'Artist bundle' : 'ZIP' : 'SafeTensor'}
              </span>
            )}
            {file && (
              <span className="text-[10px] px-2 py-1 rounded bg-bg-active text-text-muted">
                {formatBytes(file.sizeKB * 1024)}
              </span>
            )}
          </div>

          {/* Trained words */}
          {trainedWords.length > 0 && (
            <div>
              <div className="flex items-center gap-1 mb-1.5">
                <Tag size={11} className="text-text-muted" />
                <span className="text-[11px] text-text-muted uppercase tracking-wider">Trigger Words</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {trainedWords.map(word => (
                  <span
                    key={word}
                    className="text-[11px] px-2 py-0.5 rounded-full bg-bg-active text-text-secondary border border-border"
                  >
                    {word}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Description */}
          {sanitizedDescription && (
            <div>
              <div className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5">Description</div>
              <div
                className="text-xs text-text-secondary leading-relaxed max-h-[200px] overflow-y-auto bg-bg-active rounded-lg px-3 py-2 border border-border prose-sm"
                dangerouslySetInnerHTML={{ __html: sanitizedDescription }}
              />
            </div>
          )}

          {/* Target: checkpoint → base-architecture picker; lora → directory */}
          {isCheckpoint ? (
            <div>
              <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1 flex items-center gap-1.5">
                <Boxes size={12} /> Import as model
              </label>
              <select
                value={targetArchitecture}
                onChange={e => setTargetArchitecture(e.target.value)}
                disabled={checkpointArchitectureLoading || !!checkpointSupportReason}
                className={`w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue ${isH3Checkpoint ? 'hidden' : ''}`}
              >
                <option value="">
                  {checkpointArchitectureLoading ? 'Checking compatibility…' : 'Select base architecture…'}
                </option>
                {Object.entries(groupedArchs).map(([family, list]) => (
                  <optgroup key={family} label={family}>
                    {list.map(a => (
                      <option key={a.target_id || a.architecture} value={a.target_id || a.architecture}>{a.name}</option>
                    ))}
                  </optgroup>
                ))}
              </select>
              {isH3Checkpoint && (
                <div className="space-y-2">
                  <p className="text-xs text-text-secondary flex items-center gap-1.5">
                    {checkpointArchitectureLoading && <Loader2 size={12} className="animate-spin" />}
                    {checkpointArchitectureLoading ? 'Inspecting the selected H3 file…'
                      : h3Inspection?.supported ? `Verified H3 · ${h3Inspection.profile?.quantization_format === 'asym_w4a8_int8' ? 'W4A8 INT4 · ' : h3Inspection.profile?.quantization_format === 'gguf' ? `GGUF ${h3Inspection.profile.gguf_quant_types?.join(' / ') || ''} · ` : ''}${h3Inspection.profile?.sampling_profile} · ${h3Inspection.profile?.default_steps} steps`
                        : 'H3 file verification required'}
                  </p>
                  {h3Inspection?.supported && (
                    <p className="text-[10px] text-text-muted">
                      {architectures.length > 1 ? 'Adds Frames and References models sharing one checkpoint.'
                        : architectures.length === 1 ? 'Adds a Frames model for this FL2VA checkpoint.'
                          : 'Choose the checkpoint basis to identify supported modes.'}
                      {' '}Matching installed weights are verified and reused.
                    </p>
                  )}
                  {(h3Inspection?.profile?.needs_selection?.includes('native_workflow') || h3NativeWorkflow !== 'auto') && (
                    <label className="block text-[11px] text-text-secondary">
                      Checkpoint basis (as listed by the creator)
                      <select value={h3NativeWorkflow} onChange={event => setH3NativeWorkflow(event.target.value)}
                        className="mt-1 w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm">
                        <option value="auto">Detect from checkpoint metadata</option>
                        <option value="fl2va">FL2VA — first/last-frame base</option>
                        <option value="ref2va">Ref2VA / hybrid — Frames + References</option>
                      </select>
                      <span className="block mt-1 text-text-muted">Use the creator's base model to select compatible LoRAs. Ref2VA and verified reference-capable hybrids enable both modes with one download.</span>
                    </label>
                  )}
                  {(h3Inspection?.profile?.needs_selection?.includes('qkv_layout') || h3QkvLayout !== 'auto') && (
                    <label className="block text-[11px] text-text-secondary">
                      QKV row order (as listed by the creator)
                      <select value={h3QkvLayout} onChange={event => setH3QkvLayout(event.target.value)}
                        className="mt-1 w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm">
                        <option value="auto">Detect from checkpoint metadata</option>
                        <option value="grouped">Grouped Q / K / V (Comfy exports)</option>
                        <option value="interleaved">Head-interleaved (native H3 exports)</option>
                      </select>
                      <span className="block mt-1 text-text-muted">This checkpoint omits row-order metadata. Follow the creator's conversion instructions; the wrong order can produce noise.</span>
                    </label>
                  )}
                  {(h3Inspection?.profile?.needs_selection?.some(choice => choice === 'sampling_profile' || choice === 'sampling_recipe') || h3SamplingProfile !== 'auto') && (
                    <label className="block text-[11px] text-text-secondary">
                      Sampling recipe (as listed by the creator)
                      <select value={h3SamplingProfile} onChange={event => setH3SamplingProfile(event.target.value)}
                        className="mt-1 w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm">
                        <option value="auto">Detect from checkpoint metadata</option>
                        <option value="standard">Standard / non-distilled</option>
                        <option value="turbo">Baked Turbo / 8-step</option>
                        <option value="fused">Baked fused / 4-step</option>
                      </select>
                    </label>
                  )}
                </div>
              )}
              <p className="text-[10px] text-text-muted mt-1 leading-snug">
                {isH3Checkpoint
                  ? 'Supports BF16 / FP16, scaled FP8, INT8 ConvRot, W4A8 INT4, and supported GGUF quants. The layout is checked before downloading, then verified again with its SHA-256 before installation.'
                  : <>The base model this checkpoint was trained for{baseModel ? ` (CivitAI base: ${baseModel})` : ''}. Compatible SafeTensor shapes are verified before the file is installed.</>}
              </p>
              {checkpointSupportReason && (
                <div className="flex items-start gap-2 mt-2 px-3 py-2 rounded-lg bg-amber-500/10 border border-amber-500/30 text-[11px] text-text-primary leading-snug">
                  <AlertTriangle size={13} className="text-indicator-warning shrink-0 mt-0.5" />
                  <span>{checkpointSupportReason}</span>
                </div>
              )}
              {isH3Checkpoint && checkpointSupportReason && !checkpointArchitectureLoading && (
                <button onClick={() => setInspectionRetry(value => value + 1)} className="mt-1 text-[11px] text-accent-blue hover:underline">Check again</button>
              )}
            </div>
          ) : (
            adapterTargets && adapterTargets.length > 1 ? (
              <label className="block text-xs text-text-secondary">
                ACE-Step version
                <select aria-label="ACE-Step version" value={adapterArchitecture}
                  onChange={event => setAdapterChoice(event.target.value)}
                  className="mt-1 w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary">
                  <option value="">Choose the training base</option>
                  {adapterTargets.map(target => (
                    <option key={target.architecture} value={target.architecture}>{target.name}</option>
                  ))}
                </select>
              </label>
            ) : manualAllowed && loraDirs.length > 0 && (
              <div>
                <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1 block">Save to Directory</label>
                <select
                  value={targetDirOverride}
                  onChange={e => setTargetDirOverride(e.target.value)}
                  className="w-full bg-bg-tertiary border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:outline-none focus:border-accent-blue"
                >
                  <option value="">Auto ({localArch || autoTargetDir || 'loras'})</option>
                  {loraDirs.map(d => (
                    <option key={d} value={d}>{d}</option>
                  ))}
                </select>
              </div>
            )
          )}

          {/* Ask-per-download int8 (checkpoint only) */}
          {isCheckpoint && selectedTarget && canAutoQuantize && (
            <label className="flex items-start gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={autoQuantize}
                onChange={e => setAutoQuantize(e.target.checked)}
                className="w-3.5 h-3.5 rounded accent-accent-blue mt-0.5"
              />
              <span className="text-[11px] text-text-secondary leading-snug">
                Optimize VRAM (load as int8)
                <span className="block text-[10px] text-text-muted">
                  Recommended for large checkpoints — runs at roughly half the VRAM with minimal quality loss.
                  {fileBytes > 0 ? ` File: ${formatBytes(fileBytes)}.` : ''}
                </span>
              </span>
            </label>
          )}

          {/* Download button (with optional API-key advisory above) */}
          <div className="pt-2 space-y-2">
            {file && !fileSupported && (
              <p className="text-xs text-indicator-warning">Choose a supported model weight file from this version.</p>
            )}
            {activeDownload?.status === 'completed' && (activeDownload.model_type || activeDownload.adapter_architecture) && (
              <button type="button" disabled={usingAsset}
                onClick={async () => {
                  setUsingAsset(true)
                  setDownloadError(null)
                  try {
                    const installed = adapterTargets?.find(target => target.architecture === activeDownload.adapter_architecture)
                    const canUseCurrent = contextLoraBases?.some(base => base.toLowerCase() === baseModel.toLowerCase())
                      && (adapterTargets?.length === 1 || contextArchitecture === activeDownload.adapter_architecture)
                    const modelType = activeDownload.model_type || (canUseCurrent && contextModel)
                      || installed?.model_type || activeDownload.adapter_architecture || ''
                    await openAssetInStudio(modelType, {
                      adapter: activeDownload.model_type || activeDownload.music_style_id ? undefined : activeDownload.filename,
                      artistId: activeDownload.music_style_id || undefined,
                    })
                  } catch (error) {
                    setDownloadError(error instanceof Error ? error.message : 'Could not open this asset in Studio.')
                  } finally {
                    setUsingAsset(false)
                  }
                }}
                className="w-full rounded-lg bg-accent-blue px-4 py-2 text-sm text-white disabled:opacity-50">
                {usingAsset ? 'Opening Studio…' : 'Use in Studio'}
              </button>
            )}
            {downloadError && (
              <div role="alert" className="text-[11px] text-red-400 bg-red-500/10 border border-red-500/30 rounded px-2 py-1.5">{downloadError}</div>
            )}
            {activeDownload && activeDownload.status !== 'failed' ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-text-secondary">
                    {activeDownload.status === 'completed' ? (
                      <span className="flex items-center gap-1 text-accent-green"><Check size={12} /> {isCheckpoint ? 'Imported — added to models' : 'Downloaded'}</span>
                    ) : (
                      <span className="flex items-center gap-1"><Loader2 size={12} className="animate-spin" /> {activeDownload.message || 'Downloading...'}</span>
                    )}
                  </span>
                  {activeDownload.status === 'downloading' && (
                    <span className="text-text-muted">{activeDownload.progress}%</span>
                  )}
                </div>
                {activeDownload.status === 'downloading' && (
                  <div className="w-full bg-bg-active rounded-full h-1.5 overflow-hidden">
                    <div
                      className="h-full bg-accent-blue rounded-full transition-all duration-300"
                      style={{ width: `${activeDownload.progress}%` }}
                    />
                  </div>
                )}
                {/* Architecture-mismatch warnings emitted by the backend
                    after the file lands. The download itself completed
                    fine; the warning means the LoRA won't load against
                    the destination model and the user should move/replace
                    it before trying to use it. */}
                {activeDownload.status === 'completed' && activeDownload.warnings && activeDownload.warnings.length > 0 && (
                  <div className="space-y-1 mt-1">
                    {activeDownload.warnings.map((w, i) => (
                      <div key={i} className="text-[11px] text-indicator-warning bg-amber-500/10 border border-amber-500/30 rounded px-2 py-1.5 leading-snug">
                        {w}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <>
                {activeDownload?.status === 'failed' && (
                  <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/30 text-[11px] text-red-400 leading-snug">
                    Failed: {activeDownload.error || 'Download failed'}. You can retry below.
                  </div>
                )}
                {/* Inline API-key advisory shown only when no key is set.
                    Doesn't block the download (some public LoRAs are
                    available anonymously and we want to allow optimism)
                    but makes it obvious why a download might fail and
                    where to fix it. The download endpoint surfaces a
                    crisp error if the response turns out to be bogus,
                    so the user has a complete loop. */}
                {!civitaiKeySet && (
                  <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-amber-500/10 border border-amber-500/30 text-[11px] text-text-primary leading-snug">
                    <KeyRound size={12} className="text-indicator-warning shrink-0 mt-0.5" />
                    <div className="flex-1 min-w-0">
                      No CivitAI API key set. Most NSFW or restricted LoRAs
                      will fail to download.{' '}
                      <a
                        href="https://civitai.com/user/account"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-indicator-warning underline decoration-indicator-warning/40 hover:decoration-indicator-warning hover:text-indicator-warning/80"
                      >
                        Get a key
                      </a>
                      {' '}then{' '}
                      <button
                        onClick={goToCivitaiKeySettings}
                        className="text-indicator-warning underline decoration-indicator-warning/40 hover:decoration-indicator-warning hover:text-indicator-warning/80"
                      >
                        paste it in Settings
                      </button>.
                    </div>
                  </div>
                )}
                <button
                  onClick={handleDownload}
                  disabled={downloadStarting || !fileSupported || (isCheckpoint
                    ? checkpointArchitectureLoading || !!checkpointSupportReason || !selectedTarget
                    : !adapterReady)}
                  className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-accent-blue text-white text-sm rounded-lg hover:bg-accent-blue-hover transition-colors disabled:opacity-50"
                >
                  <Download size={14} />
                  {downloadStarting ? 'Verifying import…' : activeDownload?.status === 'failed'
                    ? `Retry ${file?.name || (isCheckpoint ? 'checkpoint' : 'LoRA')}`
                    : isCheckpoint
                      ? `Import ${file?.name || 'checkpoint'}`
                      : `Download ${file?.name || 'LoRA'}`}
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
