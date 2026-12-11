import { useId, useState } from 'react'
import { Clock, Monitor, RectangleHorizontal } from 'lucide-react'
import { useStore } from '../../stores/useStore'
import { ResolutionPresets } from './ResolutionPresets'
import { AspectRatioGrid } from './AspectRatioGrid'
import { DurationSlider } from './DurationSlider'
import { AudioDurationControl } from './AudioDurationControl'
import { H3MultiWindowControls } from './H3MultiWindowControls'
import { formatDuration } from '../../lib/durationPlanning'
import { composerDuration } from '../../lib/composerDuration'
import { SidebarDialog } from './SidebarPanels'
import { SidebarMenu } from './SidebarMenu'
import { isFishSpeechArchitecture } from '../../lib/fishSpeech'

/** The everyday canvas choices stay one tap away, without a permanent grid. */
export function OutputFormatControls() {
  const [expanded, setExpanded] = useState<'resolution' | 'aspect' | 'duration' | null>(null)
  const [resolutionAnchor, setResolutionAnchor] = useState<HTMLButtonElement | null>(null)
  const [aspectAnchor, setAspectAnchor] = useState<HTMLButtonElement | null>(null)
  const [durationAnchor, setDurationAnchor] = useState<HTMLButtonElement | null>(null)
  const id = useId()
  const mode = useStore(s => s.generationMode)
  const editMode = useStore(s => s.editSubMode)
  const workflow = useStore(s => s.studioVideoWorkflow)
  const imageWorkflow = useStore(s => s.studioImageWorkflow)
  const options = useStore(s => s.modelOptions)
  const preset = useStore(s => s.resolutionPreset)
  const ratio = useStore(s => s.aspectRatio)
  const duration = useStore(s => s.durationSeconds)
  const durationMode = useStore(s => s.params._duration_planning_mode ?? 'auto')
  const imageMode = useStore(s => s.params.image_mode)
  const audioMode = useStore(s => s.audioSubMode)
  const fishSpeech = mode === 'audio' && isFishSpeechArchitecture(options?.architecture)
  const fishAuto = fishSpeech && options?.speech_auto_duration && duration === 0
  const fixedDuration = mode === 'video' && options?.video_length_locked
    ? options.video_length_locked / options.fps : null
  const presetLabel = mode === 'image' || options?.fixed_resolution_presets
    ? options?.resolution_presets?.[preset]?.label
    : undefined
  const resolutionLabel = presetLabel ?? (preset === 'auto' ? 'Auto' : preset)
  const durationLabel = fixedDuration != null ? formatDuration(fixedDuration, true)
    : fishSpeech ? fishAuto ? 'Auto' : `Max ${formatDuration(duration, true)}`
    : `${durationMode === 'auto' ? 'Auto · ' : ''}${formatDuration(duration, true)}`
  const hasDuration = (mode === 'video' && imageMode !== 4)
    || (mode === 'audio' && !['sfx', 'mixer', 'revoice'].includes(audioMode) && !!options?.duration_slider)
  if ((mode === 'audio' && !hasDuration) || mode === 'tools'
    || (mode === 'avatar' && ['outpaint', 'recast', 'restyle'].includes(editMode))) return null
  const sourceAspect = mode === 'avatar' || (mode === 'video' && workflow === 'animate')
  const canResolve = mode !== 'audio' && !options?.hide_resolution_presets
  const toggle = (panel: 'resolution' | 'aspect' | 'duration') => setExpanded(value => value === panel ? null : panel)
  const chip = 'studio-setting-chip'
  if (mode === 'image' && imageWorkflow === 'image_edit') {
    return <span className={`${chip} border-border bg-bg-tertiary text-text-secondary`}
      title="Output matches the source image dimensions">
      <Monitor size={13} className="studio-setting-icon" />Source size
    </span>
  }
  return (
    <>
        {canResolve && <button ref={setResolutionAnchor} type="button" aria-label={`Resolution: ${resolutionLabel}`} aria-expanded={expanded === 'resolution'} aria-haspopup="menu"
          aria-controls={`${id}-resolution`} title="Resolution"
          onClick={() => toggle('resolution')}
          className={`${chip} ${expanded === 'resolution' ? 'border-accent-blue bg-accent-blue/10 text-text-primary' : 'border-border bg-bg-tertiary text-text-secondary hover:border-border-light'}`}>
          <Monitor size={13} className="studio-setting-icon" /><span>{resolutionLabel}</span>
        </button>}
        {mode !== 'audio' && <button ref={setAspectAnchor} type="button" aria-label={`Aspect ratio: ${sourceAspect ? 'source' : ratio}`} aria-haspopup="menu"
          aria-expanded={expanded === 'aspect'} disabled={sourceAspect}
          aria-controls={`${id}-aspect`}
          onClick={() => toggle('aspect')}
          title={sourceAspect ? 'Follows the source video framing' : 'Choose output aspect ratio'}
          className={`${chip} ${expanded === 'aspect' && !sourceAspect ? 'border-accent-blue bg-accent-blue/10 text-text-primary' : 'border-border bg-bg-tertiary text-text-secondary hover:border-border-light'}`}>
          <RectangleHorizontal size={13} className="studio-setting-icon" /><span>{sourceAspect ? 'Source' : ratio === 'auto' ? 'Auto' : ratio}</span>
        </button>}
        {hasDuration && <button ref={setDurationAnchor} type="button" aria-label={`Duration: ${durationLabel}`} aria-expanded={fixedDuration == null && expanded === 'duration'} aria-haspopup={fixedDuration == null ? 'dialog' : undefined}
          aria-controls={fixedDuration == null ? `${id}-duration` : undefined}
          disabled={fixedDuration != null}
          onClick={() => toggle('duration')} title={fixedDuration != null ? 'This model uses a fixed duration' : fishSpeech ? `${durationLabel} · speech length` : `${durationLabel} · duration and window settings`}
          className={`${chip} studio-duration-chip ${expanded === 'duration' ? 'border-accent-blue bg-accent-blue/10 text-text-primary' : 'border-border bg-bg-tertiary text-text-secondary hover:border-border-light'}`}>
          <Clock size={13} className="studio-setting-icon"/>
          <span className="flex flex-col items-center tabular-nums leading-3">
            {fixedDuration != null ? composerDuration(fixedDuration) : fishSpeech ? <>
              {!fishAuto && <span className="text-[9px] leading-[10px] text-text-muted">Max</span>}
              <span>{fishAuto ? 'Auto' : composerDuration(duration)}</span>
            </> : <>
              {durationMode === 'auto' && <span className="text-[9px] leading-[10px] text-text-muted">Auto</span>}
              <span>{composerDuration(duration)}</span>
            </>}
          </span>
        </button>}
      <SidebarMenu id={`${id}-resolution`} anchor={resolutionAnchor} open={expanded === 'resolution' && canResolve} label="Resolution" width="content" align="start" onClose={() => setExpanded(null)}>
        <ResolutionPresets menu onSelect={() => setExpanded(null)} />
      </SidebarMenu>
      <SidebarMenu id={`${id}-aspect`} anchor={aspectAnchor} open={expanded === 'aspect' && mode !== 'audio' && !sourceAspect} label="Aspect ratio" width="content" align="start" onClose={() => setExpanded(null)}>
        <AspectRatioGrid menu onSelect={() => setExpanded(null)} />
      </SidebarMenu>
      {/* Duration owns automatic window sizing. Keep it mounted while hidden. */}
      {hasDuration && fixedDuration == null && <SidebarDialog id={`${id}-duration`} variant="settings" anchor={durationAnchor} hideHeader={mode === 'video'} fixedHeight={mode === 'video' ? 360 : undefined} open={expanded === 'duration'} title={fishSpeech ? 'Speech length' : 'Duration & windows'} onClose={() => setExpanded(null)}><div className="space-y-3">
        {mode === 'audio' ? <AudioDurationControl/> : <><DurationSlider includeWindowSettings/><H3MultiWindowControls section="continuity"/></>}
      </div></SidebarDialog>}
    </>
  )
}
