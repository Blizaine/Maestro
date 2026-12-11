import { useStore } from '../../stores/useStore'
import type { ResolutionPreset } from '../../types'

export function ResolutionPresets({ menu = false, onSelect }: { menu?: boolean; onSelect?: () => void }) {
  const resolutionPreset = useStore(s => s.resolutionPreset)
  const setResolutionPreset = useStore(s => s.setResolutionPreset)
  const generationMode = useStore(s => s.generationMode)
  const aspectRatio = useStore(s => s.aspectRatio)
  const modelOptions = useStore(s => s.modelOptions)
  const isEdit = generationMode === 'avatar'

  const isImage = generationMode === 'image'
  // Model-specific lists take precedence so a family can label its native
  // tier and clearly identify higher-cost experimental canvases.
  const presets: ResolutionPreset[] = modelOptions?.resolution_preset_order?.length
    ? modelOptions.resolution_preset_order
    : (isEdit || isImage)
      ? ['auto', '480p', '540p', '720p', '1080p']
      : ['480p', '540p', '720p', '1080p']
  const selectedModelPreset = modelOptions?.resolution_presets?.[resolutionPreset]

  return (
    <div>
      {!menu && <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5 block">Resolution</label>}
      <div className={menu ? 'flex flex-col gap-0.5' : 'grid grid-cols-3 gap-1 bg-bg-tertiary rounded-lg p-0.5 border border-border'}>
        {presets.map(p => {
          const option = modelOptions?.resolution_presets?.[p]
          const size = menu && isImage ? option?.values[aspectRatio] : undefined
          const dimensions = size && /^\d+x\d+$/.test(size) ? size.replace('x', ' × ') : undefined
          return (
            <button
              key={p}
              type="button"
              role={menu ? 'menuitemradio' : undefined}
              aria-checked={menu ? resolutionPreset === p : undefined}
              aria-pressed={menu ? undefined : resolutionPreset === p}
              aria-description={dimensions}
              title={option?.hint}
              onClick={() => { setResolutionPreset(p); onSelect?.() }}
              className={`${menu ? 'flex min-h-9 items-center justify-between gap-3 px-2.5 text-left text-xs' : 'min-h-10 min-w-0 px-1 text-[10px]'} rounded-md transition-colors ${
                resolutionPreset === p
                  ? 'bg-bg-active text-text-primary'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              <span>{p === 'auto' ? 'Auto' : option?.label || p}</span>
              {menu && (
                <span aria-hidden="true" className="flex shrink-0 items-center gap-2">
                  {dimensions && <span className="tabular-nums text-text-muted">{dimensions}</span>}
                  <span className={resolutionPreset === p ? '' : 'invisible'}>✓</span>
                </span>
              )}
            </button>
          )
        })}
      </div>
      {!menu && resolutionPreset === 'auto' && (
        <p className="text-[9px] text-text-muted mt-0.5">
          {isEdit ? 'Uses source clip resolution' : isImage ? 'Matches reference image aspect ratio' : 'Auto resolution'}
        </p>
      )}
      {!menu && selectedModelPreset?.hint && (
        <p className={`mt-1 text-[9px] leading-relaxed ${
          selectedModelPreset.experimental ? 'text-indicator-warning' : 'text-text-muted'
        }`}>
          {selectedModelPreset.hint}
        </p>
      )}
    </div>
  )
}
