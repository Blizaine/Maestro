import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { LayoutTemplate, Plus, Trash2, X } from 'lucide-react'
import {
  ideogram46BoxProblem,
  ideogram46BoxStyle,
  ideogram46CanvasPoint,
  isIdeogram46Box,
  isIdeogram46Color,
  parseIdeogram46BoxDraft,
  parseIdeogram46Caption,
  parseIdeogram46Size,
  serializeIdeogram46Caption,
  validateIdeogram46Caption,
  type Ideogram46Box,
  type Ideogram46Caption,
  type Ideogram46Element,
} from '../../lib/ideogram46Layout'

type GestureMode = 'draw' | 'move' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w' | 'nw'
type Point = [number, number]
type Gesture = {
  start: Point
  box?: Ideogram46Box
  mode: GestureMode
  index: number
  selectedBefore: number
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value))
}

function handles(box: Ideogram46Box): Array<[GestureMode, number, number]> {
  const [top, left, bottom, right] = box
  return [
    ['nw', top, left], ['n', top, (left + right) / 2], ['ne', top, right],
    ['e', (top + bottom) / 2, right], ['se', bottom, right], ['s', bottom, (left + right) / 2],
    ['sw', bottom, left], ['w', (top + bottom) / 2, left],
  ]
}

function pointInside(point: Point, box: Ideogram46Box): boolean {
  return point[0] >= box[0] && point[0] <= box[2] && point[1] >= box[1] && point[1] <= box[3]
}

function elementTitle(element: Ideogram46Element, index: number): string {
  const title = element.type === 'text'
    ? (typeof element.text === 'string' && element.text.trim() ? element.text : 'Text region')
    : (typeof element.desc === 'string' && element.desc.trim() ? element.desc : 'Object region')
  return `${index + 1}. ${title}`
}

function boxDraftValue(value: unknown): string {
  return Array.isArray(value) ? JSON.stringify(value) : ''
}

function withElement(document: Ideogram46Caption, index: number, update: Ideogram46Element): Ideogram46Caption {
  const composition = document.compositional_deconstruction
  return {
    ...document,
    compositional_deconstruction: {
      ...composition,
      elements: composition.elements.map((element, elementIndex) => elementIndex === index ? update : element),
    },
  }
}

function updateElementBox(document: Ideogram46Caption, index: number, box: Ideogram46Box | null): Ideogram46Caption {
  const current = document.compositional_deconstruction.elements[index]
  if (!current) return document
  const updated = { ...current }
  if (box) updated.bbox = box
  else delete updated.bbox
  return withElement(document, index, updated)
}

export interface Ideogram46LayoutProps {
  prompt: string
  resolution?: string
  onApply: (caption: string) => void
}

export function Ideogram46Layout({ prompt, resolution, onApply }: Ideogram46LayoutProps) {
  const size = parseIdeogram46Size(resolution)
  const [open, setOpen] = useState(false)
  const [document, setDocument] = useState<Ideogram46Caption>({
    high_level_description: '',
    compositional_deconstruction: { background: '', elements: [] },
  })
  const [selected, setSelected] = useState(-1)
  const [boxDraft, setBoxDraft] = useState('')
  const [colorDraft, setColorDraft] = useState('#ff985f')
  const [error, setError] = useState('')
  const baseline = useRef('')
  const canvas = useRef<HTMLDivElement>(null)
  const dialog = useRef<HTMLElement>(null)
  const launcher = useRef<HTMLButtonElement>(null)
  const gesture = useRef<Gesture | null>(null)
  const current = document.compositional_deconstruction.elements[selected]
  const composition = document.compositional_deconstruction

  useEffect(() => {
    if (!open) return
    const launcherElement = launcher.current
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setOpen(false)
      }
    }
    window.addEventListener('keydown', closeOnEscape)
    dialog.current?.focus()
    return () => {
      window.removeEventListener('keydown', closeOnEscape)
      launcherElement?.focus()
    }
  }, [open])

  function selectElement(index: number, source = document) {
    setSelected(index)
    setBoxDraft(boxDraftValue(source.compositional_deconstruction.elements[index]?.bbox))
    setError('')
  }

  function openComposer() {
    try {
      const parsed = parseIdeogram46Caption(prompt || '')
      baseline.current = prompt || ''
      setDocument(parsed.document)
      selectElement(parsed.document.compositional_deconstruction.elements.length ? 0 : -1, parsed.document)
      setError('')
      setOpen(true)
    } catch (cause) {
      setError((cause as Error).message)
    }
  }

  function patchElement(index: number, update: Partial<Ideogram46Element>) {
    setDocument(value => {
      const element = value.compositional_deconstruction.elements[index]
      if (!element) return value
      return withElement(value, index, { ...element, ...update })
    })
  }

  function addElement(type: 'obj' | 'text') {
    const bbox: Ideogram46Box = [250, 250, 750, 750]
    const element: Ideogram46Element = type === 'text'
      ? { type, bbox, text: '', desc: '' }
      : { type, bbox, desc: '' }
    const nextIndex = composition.elements.length
    setDocument(value => ({
      ...value,
      compositional_deconstruction: {
        ...value.compositional_deconstruction,
        elements: [...value.compositional_deconstruction.elements, element],
      },
    }))
    setSelected(nextIndex)
    setBoxDraft(JSON.stringify(bbox))
    setError('')
  }

  function deleteElement() {
    if (!current) return
    const elements = composition.elements.filter((_, index) => index !== selected)
    const next = { ...document, compositional_deconstruction: { ...composition, elements } }
    const nextIndex = Math.min(selected, elements.length - 1)
    setDocument(next)
    selectElement(nextIndex, next)
  }

  function updateBox(index: number, box: Ideogram46Box) {
    patchElement(index, { bbox: box })
    if (index === selected) setBoxDraft(JSON.stringify(box))
  }

  function canvasPoint(event: PointerEvent<HTMLDivElement>): Point {
    const rect = canvas.current!.getBoundingClientRect()
    return ideogram46CanvasPoint(event.clientX, event.clientY, rect)
  }

  function handleCanvasPointerDown(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !canvas.current) return
    const rect = canvas.current.getBoundingClientRect()
    const point = ideogram46CanvasPoint(event.clientX, event.clientY, rect)
    const radiusY = 8 / Math.max(rect.height, 1) * 1000
    const radiusX = 8 / Math.max(rect.width, 1) * 1000
    let hit: { index: number; mode: GestureMode; box: Ideogram46Box } | null = null

    for (let index = composition.elements.length - 1; index >= 0; index--) {
      const box = composition.elements[index].bbox
      if (!isIdeogram46Box(box)) continue
      const handle = handles(box).find(([, y, x]) => Math.abs(point[0] - y) <= radiusY && Math.abs(point[1] - x) <= radiusX)
      if (handle) {
        hit = { index, mode: handle[0], box }
        break
      }
      if (pointInside(point, box)) {
        hit = { index, mode: 'move', box }
        break
      }
    }

    const selectedBefore = selected
    if (hit) {
      selectElement(hit.index)
      gesture.current = { start: point, box: [...hit.box], mode: hit.mode, index: hit.index, selectedBefore }
    } else {
      gesture.current = { start: point, mode: 'draw', index: -1, selectedBefore }
    }
    canvas.current.setPointerCapture(event.pointerId)
    event.preventDefault()
  }

  function handleCanvasPointerMove(event: PointerEvent<HTMLDivElement>) {
    const active = gesture.current
    if (!active || !canvas.current) return
    const point = canvasPoint(event)
    let box: Ideogram46Box

    if (active.mode === 'draw') {
      box = [
        Math.min(active.start[0], point[0]), Math.min(active.start[1], point[1]),
        Math.max(active.start[0], point[0]), Math.max(active.start[1], point[1]),
      ]
      if (box[0] === box[2] || box[1] === box[3]) return
      if (active.index < 0) {
        const nextIndex = composition.elements.length
        const element: Ideogram46Element = { type: 'obj', bbox: box, desc: '' }
        setDocument(value => ({
          ...value,
          compositional_deconstruction: {
            ...value.compositional_deconstruction,
            elements: [...value.compositional_deconstruction.elements, element],
          },
        }))
        active.index = nextIndex
        setSelected(nextIndex)
      } else {
        updateBox(active.index, box)
      }
      setBoxDraft(JSON.stringify(box))
      return
    }

    if (!active.box) return
    const [top, left, bottom, right] = active.box
    let nextTop = top
    let nextLeft = left
    let nextBottom = bottom
    let nextRight = right
    if (active.mode === 'move') {
      const dy = point[0] - active.start[0]
      const dx = point[1] - active.start[1]
      const moveY = clamp(dy, -top, 1000 - bottom)
      const moveX = clamp(dx, -left, 1000 - right)
      nextTop += moveY
      nextBottom += moveY
      nextLeft += moveX
      nextRight += moveX
    } else {
      const resizeYmin = active.mode.includes('n')
      const resizeYmax = active.mode.includes('s')
      const resizeXmin = active.mode.includes('w')
      const resizeXmax = active.mode.includes('e')
      if (resizeYmin) nextTop = clamp(point[0], 0, bottom - 1)
      if (resizeYmax) nextBottom = clamp(point[0], top + 1, 1000)
      if (resizeXmin) nextLeft = clamp(point[1], 0, right - 1)
      if (resizeXmax) nextRight = clamp(point[1], left + 1, 1000)
    }
    updateBox(active.index, [nextTop, nextLeft, nextBottom, nextRight])
  }

  function endCanvasGesture(event: PointerEvent<HTMLDivElement>) {
    const active = gesture.current
    if (!active) return
    if (event.type === 'pointercancel') {
      if (active.mode === 'draw' && active.index >= 0) {
        setDocument(value => ({
          ...value,
          compositional_deconstruction: {
            ...value.compositional_deconstruction,
            elements: value.compositional_deconstruction.elements.filter((_, index) => index !== active.index),
          },
        }))
      } else if (active.box) {
        updateBox(active.index, active.box)
      }
      const restore = document.compositional_deconstruction.elements[active.selectedBefore]
      setSelected(active.selectedBefore)
      setBoxDraft(boxDraftValue(restore?.bbox))
    }
    gesture.current = null
    if (canvas.current?.hasPointerCapture(event.pointerId)) canvas.current.releasePointerCapture(event.pointerId)
  }

  function updateSelectedFromDraft(value: string) {
    setBoxDraft(value)
    if (selected < 0) return
    if (!value.trim()) {
      setDocument(currentDocument => updateElementBox(currentDocument, selected, null))
      return
    }
    const box = parseIdeogram46BoxDraft(value)
    if (box) setDocument(currentDocument => updateElementBox(currentDocument, selected, box))
  }

  function updateSelectedType(value: 'obj' | 'text') {
    if (selected < 0 || !current) return
    const element: Ideogram46Element = { ...current, type: value }
    if (value === 'obj' && current.type === 'text') delete element.text
    if (value === 'text' && typeof element.text !== 'string') element.text = ''
    setDocument(currentDocument => withElement(currentDocument, selected, element))
  }

  function addColor() {
    if (selected < 0 || !current) return
    const palette = Array.isArray(current.color_palette) ? current.color_palette : []
    if (palette.length >= 5) {
      setError('Each element may have up to five color swatches.')
      return
    }
    patchElement(selected, { color_palette: [...palette, colorDraft.toUpperCase()] })
    setError('')
  }

  function removeColor(index: number) {
    if (!current || !Array.isArray(current.color_palette)) return
    patchElement(selected, { color_palette: current.color_palette.filter((_, colorIndex) => colorIndex !== index) })
  }

  function applyCaption() {
    if ((prompt || '') !== baseline.current) {
      setError('The main prompt changed while this composer was open. Close and reopen it to load the latest prompt.')
      return
    }

    let next = document
    if (selected >= 0) {
      if (boxDraft.trim()) {
        const box = parseIdeogram46BoxDraft(boxDraft)
        if (!box) {
          setError('Enter four finite numbers in [ymin, xmin, ymax, xmax] order, or leave the region empty.')
          return
        }
        next = updateElementBox(next, selected, box)
      } else {
        next = updateElementBox(next, selected, null)
      }
    }
    const issues = validateIdeogram46Caption(next)
    if (issues.length) {
      const firstElementIssue = /^Element (\d+):/.exec(issues[0])
      if (firstElementIssue) {
        const index = Number(firstElementIssue[1]) - 1
        setSelected(index)
        setBoxDraft(boxDraftValue(next.compositional_deconstruction.elements[index]?.bbox))
      }
      setError(issues.join(' '))
      return
    }

    onApply(serializeIdeogram46Caption(next))
    setOpen(false)
    setError('')
  }

  const fieldClass = 'w-full bg-bg-tertiary border border-border rounded p-2 text-sm text-text-primary focus:outline-none focus:ring-1 focus:ring-accent-blue'
  const palette = Array.isArray(current?.color_palette) ? current.color_palette : []
  const aspectRatio = size.width / size.height

  return <>
    <button
      ref={launcher}
      type="button"
      onClick={openComposer}
      className="flex items-center gap-1 rounded px-1.5 py-1 text-xs text-text-secondary hover:bg-bg-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue"
      title="Compose Ideogram 4.6 text and object regions"
    >
      <LayoutTemplate size={14} aria-hidden="true" />Layout
    </button>
    {!open && error && <p role="alert" className="mt-1 text-xs text-chip-red">{error}</p>}
    {open && createPortal(
      <div
        className="fixed inset-0 z-[100] flex items-start justify-center overflow-y-auto bg-black/75 p-2"
        onClick={event => { if (event.target === event.currentTarget) setOpen(false) }}
      >
        <section
          ref={dialog}
          role="dialog"
          aria-modal="true"
          aria-labelledby="ideogram46-layout-title"
          tabIndex={-1}
          className="w-full max-w-6xl max-h-[94dvh] overflow-auto rounded-xl border border-border bg-bg-primary p-3 text-text-primary sm:p-4"
        >
          <div className="mb-3 flex items-center justify-between gap-3">
            <div>
              <h2 id="ideogram46-layout-title" className="font-semibold">Ideogram 4.6 Layout</h2>
              <p className="mt-0.5 text-xs text-text-muted">Text-to-image composition. Regions use normalized [ymin, xmin, ymax, xmax] coordinates from 0 to 1000.</p>
            </div>
            <button type="button" aria-label="Close Ideogram 4.6 layout" onClick={() => setOpen(false)} className="rounded p-1 text-text-secondary hover:bg-bg-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue">
              <X size={20} aria-hidden="true" />
            </button>
          </div>
          <p className="mb-3 text-xs text-text-muted">
            Canvas: {size.width} × {size.height}. Existing style and extension fields are retained when you apply changes.
          </p>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="min-w-0">
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <button type="button" onClick={() => addElement('obj')} className="flex items-center gap-1 rounded px-2 py-1 text-sm hover:bg-bg-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue"><Plus size={14} aria-hidden="true" />Object</button>
                <button type="button" onClick={() => addElement('text')} className="flex items-center gap-1 rounded px-2 py-1 text-sm hover:bg-bg-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue"><Plus size={14} aria-hidden="true" />Text</button>
                <button type="button" disabled={!current} onClick={deleteElement} className="flex items-center gap-1 rounded px-2 py-1 text-sm hover:bg-bg-hover disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue"><Trash2 size={14} aria-hidden="true" />Delete</button>
              </div>
              <div className="flex justify-center">
                <div
                  ref={canvas}
                  data-testid="ideogram46-layout-canvas"
                  role="group"
                  aria-label={`Layout canvas, ${size.width} by ${size.height}`}
                  aria-describedby="ideogram46-canvas-help"
                  className="relative w-full touch-none select-none overflow-hidden border border-border bg-bg-tertiary"
                  style={{ aspectRatio: `${size.width} / ${size.height}`, width: `min(100%, ${(55 * aspectRatio).toFixed(3)}dvh)` }}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={handleCanvasPointerMove}
                  onPointerUp={endCanvasGesture}
                  onPointerCancel={endCanvasGesture}
                >
                  {composition.elements.map((element, index) => {
                    const box = element.bbox
                    if (!isIdeogram46Box(box)) return null
                    const selectedElement = index === selected
                    return <div key={index} className={`pointer-events-none absolute border-2 ${selectedElement ? 'border-accent-blue bg-accent-blue/15' : 'border-chip-cyan/75 bg-chip-cyan/10'}`} style={ideogram46BoxStyle(box)}>
                      <span className="max-w-full truncate bg-black/70 px-1 text-xs text-white">{element.type === 'text' && typeof element.text === 'string' && element.text ? element.text : element.type === 'text' ? 'Text' : 'Object'}</span>
                      {selectedElement && handles(box).map(([mode, y, x]) => <span key={mode} className="absolute h-2 w-2 rounded-sm border border-white bg-accent-blue" style={{ top: `${((y - box[0]) / (box[2] - box[0])) * 100}%`, left: `${((x - box[1]) / (box[3] - box[1])) * 100}%`, transform: 'translate(-50%, -50%)' }} />)}
                    </div>
                  })}
                </div>
              </div>
              <p id="ideogram46-canvas-help" className="my-2 text-xs text-text-muted">Drag on empty canvas space to draw an object region. Drag a region to move it, or drag a handle to resize. Use the region list and coordinate field for keyboard editing.</p>
              <div className="flex flex-wrap gap-2">
                {composition.elements.map((element, index) => <button type="button" className={`max-w-full truncate rounded border px-2 py-1 text-left text-xs ${index === selected ? 'border-accent-blue text-text-primary' : 'border-border text-text-secondary'}`} key={index} onClick={() => selectElement(index)} aria-pressed={index === selected}>{elementTitle(element, index)}</button>)}
              </div>
            </div>
            <div className="min-w-0 space-y-2">
              <label className="block text-sm">High-level description<textarea aria-label="High-level description" value={typeof document.high_level_description === 'string' ? document.high_level_description : ''} onChange={event => setDocument(value => ({ ...value, high_level_description: event.target.value }))} className={fieldClass} rows={2} /></label>
              <label className="block text-sm">Background description<textarea aria-label="Background description" value={typeof composition.background === 'string' ? composition.background : ''} onChange={event => setDocument(value => ({ ...value, compositional_deconstruction: { ...value.compositional_deconstruction, background: event.target.value } }))} className={fieldClass} rows={3} /></label>
              {current && <>
                <label className="block text-sm">Region type<select aria-label="Region type" value={current.type === 'text' ? 'text' : current.type === 'obj' ? 'obj' : ''} onChange={event => updateSelectedType(event.target.value as 'obj' | 'text')} className={fieldClass}>
                  {current.type !== 'obj' && current.type !== 'text' && <option value="" disabled>Choose a type</option>}
                  <option value="obj">Object</option><option value="text">Text</option>
                </select></label>
                {current.type === 'text' && <label className="block text-sm">Literal text to render<textarea aria-label="Literal text to render" value={typeof current.text === 'string' ? current.text : ''} onChange={event => patchElement(selected, { text: event.target.value })} className={fieldClass} rows={2} /></label>}
                <label className="block text-sm">Description<textarea aria-label="Region description" value={typeof current.desc === 'string' ? current.desc : ''} onChange={event => patchElement(selected, { desc: event.target.value })} className={fieldClass} rows={3} /></label>
                <label className="block text-sm">Region [ymin, xmin, ymax, xmax]<input aria-label="Region coordinates" value={boxDraft} onChange={event => updateSelectedFromDraft(event.target.value)} className={fieldClass} spellCheck={false} /></label>
                {boxDraft.trim() && ideogram46BoxProblem(parseIdeogram46BoxDraft(boxDraft)) && <p className="text-xs text-chip-orange">{ideogram46BoxProblem(parseIdeogram46BoxDraft(boxDraft))}</p>}
                <fieldset className="rounded border border-border p-2">
                  <legend className="px-1 text-sm">Color swatches (optional)</legend>
                  <div className="flex flex-wrap items-center gap-2">
                    {palette.map((color, index) => {
                      const validColor = isIdeogram46Color(color)
                      return <button
                        key={`${String(color)}-${index}`}
                        type="button"
                        title={validColor ? `Remove ${color}` : 'Remove invalid color'}
                        aria-label={validColor ? `Remove ${color} color swatch` : `Remove invalid color swatch ${index + 1}`}
                        onClick={() => removeColor(index)}
                        className="h-7 w-7 rounded border border-border focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue"
                        style={{ backgroundColor: validColor ? color : 'transparent' }}
                      >{!validColor && <span className="text-xs">?</span>}</button>
                    })}
                    <input type="color" aria-label="Choose a color swatch" value={colorDraft} onChange={event => setColorDraft(event.target.value)} className="h-8 w-10 cursor-pointer rounded border border-border bg-bg-tertiary p-0.5" />
                    <button type="button" onClick={addColor} disabled={palette.length >= 5} className="rounded border border-border px-2 py-1 text-xs hover:bg-bg-hover disabled:opacity-40 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-blue">Add swatch</button>
                  </div>
                </fieldset>
              </>}
              {error && <p role="alert" className="text-sm text-chip-red">{error}</p>}
              <button type="button" onClick={applyCaption} className="rounded bg-accent-blue px-4 py-2 font-medium text-white hover:bg-accent-blue-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-blue">Apply layout</button>
            </div>
          </div>
        </section>
      </div>, window.document.body)}
  </>
}
