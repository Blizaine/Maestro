import { useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { FILMSTRIP_FRAME_COUNT, useVideoFilmstrip } from './useVideoFilmstrip'

type TimeRange = readonly [start: number, end: number]
type DragTarget = 'start' | 'end' | 'playhead'

interface Props {
  videoUrl?: string
  duration: number
  startTime: number
  endTime: number
  onStartChange: (time: number) => void
  onEndChange: (time: number) => void
  playhead: number
  onPlayheadChange: (time: number) => void
  visibleRange?: TimeRange
  minimumRange: number
  disabled?: boolean
}

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

function formatTime(seconds: number): string {
  const hundredths = Math.round(Math.max(0, seconds) * 100)
  const minutes = Math.floor(hundredths / 6000)
  const second = Math.floor(hundredths / 100) % 60
  return `${minutes}:${String(second).padStart(2, '0')}.${String(hundredths % 100).padStart(2, '0')}`
}

export function VideoTrimFilmstrip({
  videoUrl, duration, startTime, endTime, onStartChange, onEndChange,
  playhead, onPlayheadChange, visibleRange, minimumRange, disabled = false,
}: Props) {
  const track = useRef<HTMLDivElement>(null)
  const drag = useRef<{ target: DragTarget; pointerId: number; x: number; time: number; width: number } | null>(null)
  const [dragging, setDragging] = useState<DragTarget | null>(null)
  const viewStart = visibleRange?.[0] ?? 0
  const viewEnd = visibleRange?.[1] ?? duration
  const span = viewEnd - viewStart
  const filmstrip = useVideoFilmstrip(videoUrl, viewStart, viewEnd)
  const gap = Math.min(minimumRange, duration)
  const start = Number.isFinite(startTime) ? clamp(startTime, 0, duration) : 0
  const end = Number.isFinite(endTime) ? clamp(endTime, start, duration) : duration
  const startBounds: TimeRange = [viewStart, Math.max(viewStart, Math.min(viewEnd, end - gap))]
  const endBounds: TimeRange = [Math.min(viewEnd, Math.max(viewStart, start + gap)), viewEnd]
  const playheadBounds: TimeRange = [viewStart, viewEnd]
  const percent = (time: number) => span > 0 ? clamp((time - viewStart) / span, 0, 1) * 100 : 0
  const startPercent = percent(start)
  const endPercent = percent(end)

  function updateTime(target: DragTarget, time: number) {
    const bounds = target === 'start' ? startBounds : target === 'end' ? endBounds : playheadBounds
    const next = clamp(Math.round(time * 1000) / 1000, ...bounds)
    if (target === 'start') onStartChange(next)
    else if (target === 'end') onEndChange(next)
    else onPlayheadChange(next)
  }

  function beginDrag(event: PointerEvent, target: DragTarget, time: number, seek = false) {
    const element = track.current
    if (!element || disabled || span <= 0 || event.button !== 0 || drag.current) return
    const bounds = element.getBoundingClientRect()
    if (!bounds.width) return
    event.preventDefault()
    event.stopPropagation()
    if (event.currentTarget instanceof HTMLElement) event.currentTarget.focus({ preventScroll: true })
    const initial = seek ? viewStart + span * clamp((event.clientX - bounds.left) / bounds.width, 0, 1) : time
    drag.current = { target, pointerId: event.pointerId, x: event.clientX, time: initial, width: bounds.width }
    element.setPointerCapture(event.pointerId)
    setDragging(target)
    if (seek || target === 'playhead') updateTime(target, initial)
  }

  function endDrag(event: PointerEvent) {
    if (drag.current?.pointerId !== event.pointerId) return
    drag.current = null
    setDragging(null)
  }

  function handleKey(event: KeyboardEvent, target: DragTarget, time: number, bounds: TimeRange) {
    if (disabled) return
    const step = event.shiftKey ? 1 : target === 'playhead' ? 1 / 24 : 0.1
    const next = event.key === 'Home' ? bounds[0] : event.key === 'End' ? bounds[1]
      : event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? time - step
      : event.key === 'ArrowRight' || event.key === 'ArrowUp' ? time + step : null
    if (next == null) return
    event.preventDefault()
    updateTime(target, next)
  }

  const ariaSlider = (label: string, time: number, bounds: TimeRange, target: DragTarget) => ({
    role: 'slider', tabIndex: disabled ? -1 : 0,
    'aria-label': label, 'aria-orientation': 'horizontal' as const, 'aria-disabled': disabled,
    'aria-valuemin': bounds[0], 'aria-valuemax': bounds[1], 'aria-valuenow': clamp(time, ...bounds),
    'aria-valuetext': formatTime(time),
    onPointerDown: (event: PointerEvent) => beginDrag(event, target, time),
    onKeyDown: (event: KeyboardEvent) => handleKey(event, target, time, bounds),
  })

  return (
    <div className="space-y-1.5">
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-1.5 text-[10px] tabular-nums text-text-secondary">
        <span>In <span className="font-medium text-text-primary">{formatTime(start)}</span></span>
        <span className="text-accent-blue">{formatTime(end - start)} selected</span>
        <span className="text-right">Out <span className="font-medium text-text-primary">{formatTime(end)}</span></span>
      </div>
      <div ref={track} role="group" aria-label="Video trim timeline"
        className={`relative mx-3 mt-3 h-14 cursor-crosshair touch-none select-none rounded-md bg-bg-secondary ${disabled ? 'pointer-events-none opacity-50' : ''}`}
        onPointerDown={event => beginDrag(event, 'playhead', playhead, true)}
        onPointerMove={event => {
          const gesture = drag.current
          if (disabled || !gesture || gesture.pointerId !== event.pointerId) return
          const time = gesture.time + (event.clientX - gesture.x) / gesture.width * span
          updateTime(gesture.target, clamp(time, viewStart, viewEnd))
        }}
        onPointerUp={endDrag} onPointerCancel={endDrag} onLostPointerCapture={endDrag}
      >
        <div aria-hidden="true" className="pointer-events-none absolute inset-0 grid grid-cols-10 overflow-hidden rounded-md">
          {Array.from({ length: FILMSTRIP_FRAME_COUNT }, (_, index) => {
            const frame = filmstrip?.frames[index]
            return frame
              ? <img key={index} src={frame} alt="" draggable={false} className="h-full min-w-0 w-full object-cover" />
              : <div key={index} className="border-r border-border/50 bg-bg-secondary last:border-r-0" />
          })}
        </div>
        {!filmstrip?.frames.length && (
          <span role="status" className="pointer-events-none absolute inset-0 flex items-center justify-center px-7 text-center text-[10px] text-text-secondary">
            {videoUrl && !filmstrip?.complete ? 'Loading filmstrip…' : 'Frame previews unavailable'}
          </span>
        )}
        <div className="pointer-events-none absolute inset-y-0 left-0 rounded-l-md bg-black/60" style={{ width: `${startPercent}%` }} />
        <div className="pointer-events-none absolute inset-y-0 right-0 rounded-r-md bg-black/60" style={{ width: `${100 - endPercent}%` }} />
        <div className="pointer-events-none absolute inset-y-0 rounded-sm border-y-2 border-accent-blue"
          style={{ left: `${startPercent}%`, right: `${100 - endPercent}%` }} />
        {(['start', 'end'] as const).map(target => (
          <div key={target} {...(target === 'start' ? ariaSlider('Selection in point', start, startBounds, target) : ariaSlider('Selection out point', end, endBounds, target))}
            className={`absolute inset-y-0 z-10 flex w-6 cursor-ew-resize items-center rounded outline-none focus-visible:ring-2 focus-visible:ring-white ${target === 'start' ? '-translate-x-full justify-end' : 'justify-start'} ${dragging === target ? 'bg-accent-blue/35' : 'hover:bg-accent-blue/20'}`}
            style={{ left: `${target === 'start' ? startPercent : endPercent}%` }}>
            <span className="h-full w-2.5 rounded-sm bg-accent-blue shadow-md">
              <span className="mx-auto mt-3 block h-5 w-0.5 rounded bg-white/80" />
            </span>
          </div>
        ))}
        {playhead >= viewStart && playhead <= viewEnd && (
          <div className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-white shadow-[0_0_2px_1px_#000]"
            style={{ left: `${percent(playhead)}%` }}>
            <div {...ariaSlider('Playhead', playhead, playheadBounds, 'playhead')}
              className="pointer-events-auto absolute -left-3 -top-2 flex h-5 w-6 cursor-ew-resize items-start justify-center rounded outline-none focus-visible:ring-2 focus-visible:ring-accent-blue">
              <span className="h-3 w-3 rounded-sm border border-black/60 bg-white" />
            </div>
          </div>
        )}
      </div>
      <div aria-hidden="true" className="mx-3 flex justify-between text-[9px] tabular-nums text-text-muted">
        <span>{formatTime(viewStart)}</span><span>{formatTime(viewStart + span / 2)}</span><span>{formatTime(viewEnd)}</span>
      </div>
    </div>
  )
}
