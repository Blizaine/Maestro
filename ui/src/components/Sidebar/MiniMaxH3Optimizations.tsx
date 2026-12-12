import { useEffect, useState } from 'react'
import { AlertTriangle, ChevronDown, Gauge, Layers, Zap } from 'lucide-react'
import { useStore } from '../../stores/useStore'
import type { ModelOptions } from '../../types'
import { InfoTooltip } from './InfoTooltip'
import { readPersistentDisclosure, writePersistentDisclosure } from '../../lib/persistentDisclosure'
import { isPikaFlexModelType } from '../../lib/h3Memory'

const H3_OPTIMIZATIONS_EXPANDED_KEY = 'maestro-h3-optimizations-expanded'

/** Main-sidecar controls for H3's independent speed optimizations. */
export function MiniMaxH3Optimizations() {
  const [expanded, setExpanded] = useState(() => (
    readPersistentDisclosure(H3_OPTIMIZATIONS_EXPANDED_KEY, true)
  ))
  const modelOptions = useStore(s => s.modelOptions)
  const params = useStore(s => s.params)
  const pikaFlex = isPikaFlexModelType(params.model_type, modelOptions)
  const option = pikaFlex ? undefined : modelOptions?.minimax_h3_turbo
  const advisory = useStore(s => s.modelOptions?.minimax_h3_runtime_advisory)
  const currentSteps = useStore(s => s.params.num_inference_steps)
  const defaultSteps = useStore(s => s.modelOptions?.minimax_h3_turbo?.unaccelerated_steps
    ?? s.modelOptions?.default_num_inference_steps)
  const activatedLoras = useStore(s => s.params.activated_loras)
  const setParam = useStore(s => s.setParam)
  const toggleLora = useStore(s => s.toggleLora)
  const setLoraWeight = useStore(s => s.setLoraWeight)
  const selectModel = useStore(s => s.selectModel)

  useEffect(() => {
    writePersistentDisclosure(H3_OPTIMIZATIONS_EXPANDED_KEY, expanded)
  }, [expanded])

  const turboPresets: NonNullable<ModelOptions['minimax_h3_turbo']>['presets'] = option?.presets?.length
    ? option.presets
    : option
      ? [{
          id: option.preset_id,
          label: option.version_label,
          status: 'validated',
          filename: option.filename,
          steps: option.steps,
          weight: option.weight,
          weight_min: 0.5,
          weight_max: 1.0,
          description: option.guide,
          revision: '',
        }]
      : []
  const turboEnabled = !pikaFlex && params.minimax_h3_turbo_mode === true
  const defaultTurboPreset = (
    turboPresets.find(preset => preset.id === option?.preset_id)
    || turboPresets[0]
  )
  const configuredTurboPreset = turboPresets.find(
    preset => preset.id === params.minimax_h3_turbo_preset,
  )
  // A disabled recipe starts from Maestro's current recommendation when it
  // is enabled again. Preserve a user's alternate checkpoint while Turbo is
  // actively selected, but do not let the former six-step default remain a
  // hidden default forever in persisted pre-PDD state.
  const selectedTurboPreset = turboEnabled
    ? (configuredTurboPreset || defaultTurboPreset)
    : defaultTurboPreset
  const architecture = String(modelOptions?.architecture || '')
  const isH3 = architecture.startsWith('minimax_h3')
  const fusedTurbo = modelOptions?.minimax_h3_fused_turbo === true
  const solEnabled = params.override_attention === 'sol'
  const slaEnabled = params.override_attention === 'sla'
  const vedaEnabled = params.override_attention === 'veda'
  const cacheEnabled = !pikaFlex && params.skip_steps_cache_type === 'first_block'
  const compression = modelOptions?.minimax_h3_reference_compression
  const compressionEnabled = !!compression && params.custom_settings?.h3_reference_compression === 'on'
  const compressionConflict = turboEnabled || cacheEnabled
    ? 'Turn off Turbo and First Block Cache to use this option.'
    : compression?.blocked_attention.includes(params.override_attention || '')
      ? 'Switch to dense attention to use this option.'
      : ''
  const solSupported = modelOptions?.sol_attention_status?.supported === true
  const slaSupported = modelOptions?.sla_attention_status?.supported === true
  const slaFallbackActive = pikaFlex && slaEnabled && !slaSupported
  const slaExperimental = modelOptions?.sla_attention_experimental === true
  const vedaStatus = modelOptions?.veda_attention_status
  const vedaSupported = vedaStatus?.supported === true
  const vedaExperimental = modelOptions?.veda_attention_experimental === true
  const activeCount = [turboEnabled, solEnabled && solSupported, slaEnabled && slaSupported, vedaEnabled && vedaSupported, cacheEnabled, compressionEnabled].filter(Boolean).length

  if (!isH3 && !advisory) return null

  const handleTurboChange = (checked: boolean) => {
    if (!option || !selectedTurboPreset) return
    setParam('minimax_h3_turbo_preset', selectedTurboPreset.id)
    setParam('minimax_h3_turbo_mode', checked)
    if (checked) {
      for (const preset of turboPresets) {
        if (
          preset.filename !== selectedTurboPreset.filename
          && activatedLoras.includes(preset.filename)
        ) {
          toggleLora(preset.filename)
        }
      }
      if (!activatedLoras.includes(selectedTurboPreset.filename)) {
        toggleLora(selectedTurboPreset.filename)
      }
      // Keep the managed adapter visible in Advanced so users can tune the
      // selected preset's starting weight after enabling the recipe.
      setLoraWeight(selectedTurboPreset.filename, 0, selectedTurboPreset.weight)
      setParam('num_inference_steps', selectedTurboPreset.steps)
      if (selectedTurboPreset.generation_settings?.guidance_scale != null) {
        setParam('guidance_scale', selectedTurboPreset.generation_settings.guidance_scale)
      }
      setParam('minimax_h3_turbo_mode', true)
    } else {
      for (const preset of turboPresets) {
        if (activatedLoras.includes(preset.filename)) {
          toggleLora(preset.filename)
        }
      }
      if (currentSteps === selectedTurboPreset.steps && defaultSteps != null) {
        setParam('num_inference_steps', defaultSteps)
      }
    }
  }

  const handleTurboPresetChange = (presetId: string) => {
    const nextPreset = turboPresets.find(preset => preset.id === presetId)
    if (!nextPreset) return
    for (const preset of turboPresets) {
      if (
        preset.filename !== nextPreset.filename
        && activatedLoras.includes(preset.filename)
      ) {
        toggleLora(preset.filename)
      }
    }
    setParam('minimax_h3_turbo_preset', nextPreset.id)
    if (turboEnabled) {
      if (!activatedLoras.includes(nextPreset.filename)) {
        toggleLora(nextPreset.filename)
      }
      setLoraWeight(nextPreset.filename, 0, nextPreset.weight)
      setParam('num_inference_steps', nextPreset.steps)
      if (nextPreset.generation_settings?.guidance_scale != null) {
        setParam('guidance_scale', nextPreset.generation_settings.guidance_scale)
      }
      setParam('minimax_h3_turbo_mode', true)
    }
  }

  const handleFirstBlockCacheChange = (checked: boolean) => {
    setParam('skip_steps_cache_type', checked ? 'first_block' : '')
    if (checked && params.skip_steps_multiplier == null) {
      setParam(
        'skip_steps_multiplier',
        modelOptions?.default_skip_steps_multiplier ?? 0.08,
      )
    }
  }

  const useRecommendedPrunedTurbo = () => {
    const recommendedModel = advisory?.recommended_model_type
    if (!recommendedModel || !option || !selectedTurboPreset) return

    // Model switching is synchronous in Zustand even though its option/default
    // fetches continue in the background. Rebuild the managed Turbo selection
    // from the new state after selectModel intentionally resets LoRAs.
    selectModel(recommendedModel)
    const next = useStore.getState()
    next.setParam('minimax_h3_turbo_preset', selectedTurboPreset.id)
    next.setParam('minimax_h3_turbo_mode', true)
    if (!next.params.activated_loras.includes(selectedTurboPreset.filename)) {
      next.toggleLora(selectedTurboPreset.filename)
    }
    next.setLoraWeight(selectedTurboPreset.filename, 0, selectedTurboPreset.weight)
    next.setParam('num_inference_steps', selectedTurboPreset.steps)
  }

  const solHelp = solSupported
    ? 'Uses H3-aware sparse attention with exact reference and audio conditioning. Its compiled kernels are cached across restarts, and unsupported calls fall back automatically.'
    : `${modelOptions?.sol_attention_status?.reason || 'Sol Engine is unavailable in this runtime.'} On supported hardware, run Maestro's normal Pinokio Update to install or repair the H3 performance runtime.`

  return (
    <div className="space-y-2">
      {advisory && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2">
          <div className="flex items-start gap-2">
            <AlertTriangle size={13} className="mt-0.5 shrink-0 text-indicator-warning" />
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-medium text-text-primary">
                {advisory.title}
              </div>
              <p className="mt-1 text-[10px] leading-relaxed text-text-secondary">
                {advisory.message}
              </p>
              {advisory.recommended_model_type && option && (
                <button
                  type="button"
                  onClick={useRecommendedPrunedTurbo}
                  className="mt-2 rounded-md bg-amber-500/20 px-2 py-1 text-[10px] font-medium text-indicator-warning transition-colors hover:bg-amber-500/30"
                >
                  Use Pruned Turbo
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {(option || modelOptions?.sol_attention || modelOptions?.sla_attention || modelOptions?.first_block_cache || compression) && (
        <section className="overflow-hidden rounded-lg border border-border bg-bg-tertiary/35">
          <button
            type="button"
            onClick={() => setExpanded(value => !value)}
            aria-expanded={expanded}
            className={`flex w-full items-center justify-between px-3 py-2 text-left transition-colors hover:bg-bg-tertiary/70 ${
              expanded ? 'border-b border-border/70' : ''
            }`}
          >
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-text-secondary">
                H3 Optimizations
              </span>
              <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[8px] font-medium uppercase tracking-wider text-indicator-warning">
                Experimental
              </span>
            </div>
            <span className="flex items-center gap-1.5">
              <span className={`text-[9px] ${activeCount ? 'text-accent-blue' : 'text-text-muted'}`}>
                {activeCount ? `${activeCount} active` : 'Optional'}
              </span>
              <ChevronDown
                size={13}
                className={`text-text-muted transition-transform ${expanded ? 'rotate-180' : ''}`}
              />
            </span>
          </button>

          {expanded && (
            <div className="divide-y divide-border/60">
            {fusedTurbo && (
              <div className="bg-amber-500/8 px-3 py-2.5">
                <div className="flex items-start gap-2">
                  <Zap size={13} className="mt-0.5 shrink-0 text-indicator-warning" />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">
                      Fused Turbo Recipe
                    </span>
                    <span className="mt-0.5 block text-[9px] leading-relaxed text-text-muted">
                      Turbo and Mystic are baked in. Four steps is the default; Total Steps can be adjusted from 4-12 in Advanced. SLA is the default attention; Veda is experimental. Compatible H3 LoRAs are experimental. Extra Turbo/PDD and VDN adapters, Sol Engine, and First Block Cache remain disabled.
                    </span>
                  </span>
                </div>
              </div>
            )}
            {option && (
              <div className={`flex items-center gap-2 px-3 py-2 transition-colors ${
                turboEnabled ? 'bg-accent-blue/10' : ''
              }`}>
                <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 select-none">
                  <input
                    type="checkbox"
                    checked={turboEnabled}
                    onChange={event => handleTurboChange(event.target.checked)}
                    className="accent-accent-blue"
                  />
                  <Zap size={13} className={turboEnabled ? 'text-accent-blue' : 'text-text-muted'} />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">Turbo</span>
                    <span className="block text-[9px] text-text-muted">
                      {selectedTurboPreset?.steps ?? option.steps}-step / {selectedTurboPreset?.label ?? option.version_label}
                    </span>
                  </span>
                </label>
                <InfoTooltip
                  label="About H3 Turbo mode"
                  text={selectedTurboPreset?.description || option.guide}
                />
              </div>
            )}

            {option && turboEnabled && selectedTurboPreset && turboPresets.length > 1 && (
              <div className="space-y-1.5 bg-bg-secondary/35 px-3 py-2">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="h3-turbo-checkpoint"
                    className="text-[9px] font-medium uppercase tracking-wider text-text-muted"
                  >
                    Turbo checkpoint
                  </label>
                  <span className={`rounded px-1.5 py-0.5 text-[8px] font-medium uppercase tracking-wider ${
                    selectedTurboPreset.status === 'candidate'
                      ? 'bg-amber-500/15 text-indicator-warning'
                      : 'bg-accent-blue/10 text-accent-blue'
                  }`}>
                    {selectedTurboPreset.status}
                  </span>
                </div>
                <select
                  id="h3-turbo-checkpoint"
                  value={selectedTurboPreset.id}
                  onChange={event => handleTurboPresetChange(event.target.value)}
                  className="w-full rounded-md border border-border bg-bg-secondary px-2 py-1.5 text-[10px] text-text-primary outline-none focus:border-accent-blue"
                >
                  {turboPresets.map(preset => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label}
                    </option>
                  ))}
                </select>
                <p className="text-[9px] leading-relaxed text-text-muted">
                  Starts at {selectedTurboPreset.weight.toFixed(2)} strength; tune it in Advanced.
                </p>
              </div>
            )}

            {compression && (
              <div className="flex items-center gap-2 px-3 py-2">
                <label className="flex min-w-0 flex-1 items-center gap-2.5">
                  <input
                    type="checkbox"
                    checked={compressionEnabled}
                    disabled={!!compressionConflict && !compressionEnabled}
                    onChange={event => setParam('custom_settings', {
                      ...params.custom_settings,
                      h3_reference_compression: event.target.checked ? 'on' : 'off',
                    })}
                    className="accent-accent-blue"
                  />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">Compress references</span>
                    <span className="block text-[9px] text-text-muted">
                      {compressionConflict || 'Reduce visual reference tokens with CodecOPSD.'}
                    </span>
                  </span>
                </label>
                <InfoTooltip
                  label="About reference compression"
                  text="Keeps the most informative parts of reference images and videos to reduce denoising work. Compare fine details with compression off."
                />
              </div>
            )}

            {pikaFlex && (
              <div className="flex items-center gap-3 px-3 py-2">
                <div className="min-w-0 flex-1">
                  <label htmlFor="pika-dense-attention" className="block text-[11px] font-medium text-text-primary">Dense attention</label>
                  <p className="text-[9px] text-text-muted">{slaFallbackActive ? 'SLA is selected; dense fallback is active on this GPU.' : 'Choosing a dense backend turns sparse attention off.'}</p>
                </div>
                <select
                  id="pika-dense-attention"
                  value={slaFallbackActive ? 'fallback' : solEnabled || slaEnabled ? 'sparse' : params.override_attention === 'sdpa' ? 'sdpa' : 'sage2'}
                  onChange={event => setParam('override_attention', event.target.value as 'sage2' | 'sdpa')}
                  className="rounded-md border border-border bg-bg-secondary px-2 py-1.5 text-[10px] text-text-primary outline-none focus:border-accent-blue"
                >
                  {slaFallbackActive && <option value="fallback" disabled>Dense fallback active</option>}
                  {(solEnabled || slaEnabled) && !slaFallbackActive && <option value="sparse" disabled>Sparse attention active</option>}
                  <option value="sage2">Sage2</option>
                  <option value="sdpa">SDPA</option>
                </select>
              </div>
            )}

            {modelOptions?.sol_attention && (
              <div className={`flex items-center gap-2 px-3 py-2 transition-colors ${
                solEnabled ? 'bg-accent-blue/10' : ''
              } ${solSupported ? '' : 'opacity-65'}`}>
                <label className={`flex min-w-0 flex-1 items-center gap-2.5 select-none ${
                  solSupported ? 'cursor-pointer' : 'cursor-not-allowed'
                }`}>
                  <input
                    type="checkbox"
                    checked={solEnabled}
                    disabled={!solSupported}
                    onChange={event => setParam(
                      'override_attention',
                      event.target.checked ? 'sol' : '',
                    )}
                    className="accent-accent-blue"
                  />
                  <Gauge size={13} className={solEnabled ? 'text-accent-blue' : 'text-text-muted'} />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">Sol Engine{pikaFlex ? ' — Experimental' : ''}</span>
                    <span className="block text-[9px] text-text-muted">
                      {solSupported ? 'H3 sparse attention' : 'Unavailable in this runtime'}
                    </span>
                  </span>
                </label>
                <InfoTooltip label="About H3 Sol Engine" text={solHelp} />
              </div>
            )}

            {modelOptions?.sol_attention && !pikaFlex && (
              <label className="flex cursor-pointer items-center gap-2.5 px-3 py-2 text-[11px] text-text-primary">
                <input
                  type="checkbox"
                  className="accent-accent-blue"
                  checked={params.override_attention === 'sol3'}
                  onChange={event => setParam('override_attention', event.target.checked ? 'sol3' : '')}
                />
                <span>
                  Sol3 · Experimental
                  <span className="block text-[9px] text-text-muted">Uses SparseGP when available</span>
                </span>
              </label>
            )}

            {modelOptions?.sla_attention && (
              <div className={`flex items-center gap-2 px-3 py-2 transition-colors ${
                slaEnabled ? 'bg-accent-blue/10' : ''
              }`}>
                <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 select-none">
                  <input
                    type="checkbox"
                    checked={slaEnabled}
                    onChange={event => setParam(
                      'override_attention',
                      event.target.checked ? 'sla' : modelOptions.sla_attention_default ? 'sdpa' : '',
                    )}
                    className="accent-accent-blue"
                  />
                  <Gauge size={13} className={slaEnabled ? 'text-accent-blue' : 'text-text-muted'} />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">
                      SLA Sparse Attention{slaExperimental ? ' — Experimental' : ''}
                    </span>
                    <span className="block text-[9px] text-text-muted">
                      {slaSupported
                        ? slaExperimental ? pikaFlex ? 'Default on supported GPUs; compare motion and audio' : 'Optional acceleration; compare motion and audio' : 'Published FastH3 sparse recipe'
                        : 'Safe dense fallback when unavailable'}
                    </span>
                  </span>
                </label>
                <InfoTooltip
                  label="About H3 SLA"
                  text={slaSupported
                    ? slaExperimental
                      ? pikaFlex ? 'Default on supported GPUs. Uses 90% block-sparse attention and safely falls back to dense attention when unavailable. Compare motion and audio; the first use compiles Triton kernels.' : 'Uses 90% block-sparse attention on this Full or Pruned checkpoint. Off by default; speed, motion, reference fidelity and audio quality need comparison. The first use compiles Triton kernels. Reference and audio prefix rows stay protected.'
                      : 'Uses the checkpoint author\'s 90% block-sparse SLA recipe. The first use compiles and caches Triton kernels; reference and audio prefix rows stay protected.'
                    : `${modelOptions?.sla_attention_status?.reason || 'SLA is unavailable in this runtime.'} Maestro will automatically use dense attention.`}
                />
              </div>
            )}

            {modelOptions?.veda_attention === true && (
              <div className={`flex items-center gap-2 px-3 py-2 transition-colors ${
                vedaEnabled ? 'bg-accent-blue/10' : ''
              } ${vedaSupported ? '' : 'opacity-65'}`}>
                <label className={`flex min-w-0 flex-1 items-center gap-2.5 select-none ${
                  vedaSupported ? 'cursor-pointer' : 'cursor-not-allowed'
                }`}>
                  <input
                    type="checkbox"
                    checked={vedaEnabled}
                    disabled={!vedaSupported}
                    onChange={event => setParam(
                      'override_attention',
                      event.target.checked ? 'veda' : '',
                    )}
                    className="accent-accent-blue"
                  />
                  <Gauge size={13} className={vedaEnabled ? 'text-accent-blue' : 'text-text-muted'} />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">
                      Veda Sparse Attention{vedaExperimental ? ' — Experimental' : ''}
                    </span>
                    <span className="block text-[9px] text-text-muted">
                      {vedaSupported
                        ? 'First use downloads a predictor; compare quality'
                        : vedaStatus?.reason || 'Unavailable in this runtime'}
                    </span>
                  </span>
                </label>
                <InfoTooltip
                  label="About H3 Veda Sparse Attention"
                  text={vedaSupported
                    ? 'Uses the existing H3 model with a Veda predictor downloaded on first use (about 281 MB for INT8 ConvRot or 551 MB for BF16). Compare motion, reference fidelity, and audio quality.'
                    : `${vedaStatus?.reason || 'Veda is unavailable in this runtime.'} The toggle is disabled on unsupported hardware.`}
                />
              </div>
            )}

            {!pikaFlex && modelOptions?.model_type === params.model_type && modelOptions.first_block_cache && (
              <div className={`flex items-center gap-2 px-3 py-2 transition-colors ${
                cacheEnabled ? 'bg-accent-blue/10' : ''
              }`}>
                <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 select-none">
                  <input
                    type="checkbox"
                    checked={cacheEnabled}
                    onChange={event => handleFirstBlockCacheChange(event.target.checked)}
                    className="accent-accent-blue"
                  />
                  <Layers size={13} className={cacheEnabled ? 'text-accent-blue' : 'text-text-muted'} />
                  <span className="min-w-0">
                    <span className="block text-[11px] font-medium text-text-primary">First Block Cache</span>
                    <span className="block text-[9px] text-text-muted">Reuse stable denoising work</span>
                  </span>
                </label>
                <InfoTooltip
                  label="About H3 First Block Cache"
                  text="Reuses stable transformer work after warmup. It is most effective on longer, higher-step H3 runs and can be combined with Turbo and Sol Engine. Threshold and warmup tuning remain in Advanced."
                />
              </div>
            )}
            </div>
          )}
        </section>
      )}
    </div>
  )
}
