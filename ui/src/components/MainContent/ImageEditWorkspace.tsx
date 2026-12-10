import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type SyntheticEvent } from 'react'
import { Brush, Columns2, Ellipsis, Eraser, History, ImagePlus, Images, Loader2, MessageSquare, Minus, MoveHorizontal, Plus, ScanSearch, Square, Trash2, WandSparkles, X, ZoomIn, ZoomOut } from 'lucide-react'
import { fitImageToStage, mapPointerToImage, type ImageEditPoint } from './imageEditGeometry'
import { useImageEditSelection, type ImageEditObjectMask, type ObjectSelectionIntent, type ObjectSelectionScope } from './useImageEditSelection'

export interface ImageEditAsset {
  id: string
  label: string
  url: string
}

export interface ImageEditVersion extends ImageEditAsset {
  /** The version currently used as the edit source. */
  isBase?: boolean
  /** The version currently selected in the history strip. */
  isSelected?: boolean
}

export interface ImageEditWorkspaceProps {
  source?: ImageEditAsset
  result?: ImageEditAsset
  versions: ImageEditVersion[]
  onChooseVersion: (id: string) => void
  onUseResult: () => void
  onMaskChange: (mask: File | null) => void
  onMaskPendingChange?: (pending: boolean) => void
  maskFile?: File
  maskUrl?: string
  allowMask?: boolean
  compact?: boolean
  onShowGallery?: () => void
  onDescribeEdit?: () => void
}

type DrawTool = 'brush' | 'rectangle' | 'erase'
type MaskTool = DrawTool | 'object'
type CanvasView = 'edit' | 'result' | 'compare'
type PreviewRect = { sourceKey: string; start: ImageEditPoint; end: ImageEditPoint }
type MaskCommit = { sourceKey: string; sequence: number }
type ManualMaskEdit =
  | { tool: 'brush' | 'erase'; points: ImageEditPoint[]; width: number }
  | { tool: 'rectangle'; start: ImageEditPoint; end: ImageEditPoint }

type ActiveStroke = {
  sourceKey: string
  pointerId: number
  tool: MaskTool
  start: ImageEditPoint
  startClient: ImageEditPoint
  points: ImageEditPoint[]
  width: number
  changed: boolean
}

type PendingObjectTap = {
  point: ImageEditPoint
  client: ImageEditPoint
  time: number
  pointerType: string
  timer: number
}

const paintThreshold = 6
const doubleTapDelay = 260

const buttonClass = 'inline-flex min-h-9 items-center justify-center gap-1.5 rounded-lg border border-border bg-bg-tertiary px-2.5 text-xs font-medium text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-blue disabled:cursor-not-allowed disabled:opacity-40'
const activeButtonClass = 'border-accent-blue/70 bg-accent-blue/15 text-text-primary'
const compactButtonBase = 'inline-flex h-10 shrink-0 items-center justify-center rounded-lg border text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-blue disabled:opacity-40 min-[360px]:h-11'
const compactButtonClass = `${compactButtonBase} w-10 min-[360px]:w-11`
const compactMaskToolbarButton = `${compactButtonBase} w-9 min-[360px]:w-10 min-[390px]:w-11`
const drawingTools: { tool: MaskTool; label: string; name: string; title: string; icon: typeof Brush }[] = [
  { tool: 'object', label: 'Object', name: 'Object select tool', title: 'Select an object or detail', icon: ScanSearch },
  { tool: 'brush', label: 'Brush', name: 'Brush mask tool', title: 'Brush mask', icon: Brush },
  { tool: 'rectangle', label: 'Rectangle', name: 'Rectangle mask tool', title: 'Rectangle mask', icon: Square },
  { tool: 'erase', label: 'Erase', name: 'Erase mask', title: 'Erase mask', icon: Eraser },
]

function drawBrushPoint(
  context: CanvasRenderingContext2D,
  point: ImageEditPoint,
  width: number,
  erase: boolean,
) {
  context.save()
  context.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
  context.fillStyle = '#fff'
  context.beginPath()
  context.arc(point.x, point.y, Math.max(1, width) / 2, 0, Math.PI * 2)
  context.fill()
  context.restore()
}

function drawBrushLine(
  context: CanvasRenderingContext2D,
  from: ImageEditPoint,
  to: ImageEditPoint,
  width: number,
  erase: boolean,
) {
  context.save()
  context.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
  context.strokeStyle = '#fff'
  context.lineWidth = Math.max(1, width)
  context.lineCap = 'round'
  context.lineJoin = 'round'
  context.beginPath()
  context.moveTo(from.x, from.y)
  context.lineTo(to.x, to.y)
  context.stroke()
  context.restore()
}


function fillMaskRectangle(context: CanvasRenderingContext2D, start: ImageEditPoint, end: ImageEditPoint) {
  context.fillStyle = '#fff'
  context.fillRect(
    Math.min(start.x, end.x),
    Math.min(start.y, end.y),
    Math.max(1, Math.abs(end.x - start.x)),
    Math.max(1, Math.abs(end.y - start.y)),
  )
}

function drawManualEdit(context: CanvasRenderingContext2D, edit: ManualMaskEdit) {
  if (edit.tool === 'rectangle') {
    fillMaskRectangle(context, edit.start, edit.end)
    return
  }
  const [start, ...points] = edit.points
  drawBrushPoint(context, start, edit.width, edit.tool === 'erase')
  let last = start
  for (const point of points) {
    drawBrushLine(context, last, point, edit.width, edit.tool === 'erase')
    last = point
  }
}

export function ImageEditWorkspace({
  source,
  result,
  versions,
  onChooseVersion,
  onUseResult,
  onMaskChange,
  onMaskPendingChange,
  maskFile,
  maskUrl,
  allowMask = true,
  compact = false,
  onShowGallery,
  onDescribeEdit,
}: ImageEditWorkspaceProps) {
  const sourceKey = source ? `${source.id}\u0000${source.url}` : ''
  const resultKey = result ? `${result.id}\u0000${result.url}` : ''
  const stageRef = useRef<HTMLDivElement>(null)
  const sheetRef = useRef<HTMLDialogElement>(null)
  const frameRef = useRef<HTMLDivElement>(null)
  const maskCanvasRef = useRef<HTMLCanvasElement>(null)
  const handPaintRef = useRef<ManualMaskEdit[]>([])
  const restoredMaskRef = useRef<ImageData | null>(null)
  const objectMasksRef = useRef<readonly ImageEditObjectMask[]>([])
  const pointPendingRef = useRef(false)
  const pendingTapRef = useRef<PendingObjectTap | null>(null)
  const outlineId = useId()
  const activeStrokeRef = useRef<ActiveStroke | null>(null)
  const latestMaskCommitRef = useRef<MaskCommit | null>(null)
  const maskSequenceRef = useRef(0)
  const hasMaskRef = useRef(false)
  const currentSourceKeyRef = useRef(sourceKey)
  const onMaskChangeRef = useRef(onMaskChange)
  const maskPendingCallback = useRef(onMaskPendingChange)

  const [stageSize, setStageSize] = useState({ width: 0, height: 0 })
  const [sourceNaturalSize, setSourceNaturalSize] = useState({ width: 0, height: 0 })
  const [loadedSourceKey, setLoadedSourceKey] = useState('')
  const [failedSourceKey, setFailedSourceKey] = useState('')
  const [failedResultKey, setFailedResultKey] = useState('')
  const [zoomState, setZoomState] = useState({ sourceKey, value: 1 })
  const [tool, setTool] = useState<MaskTool>('object')
  const [sheet, setSheet] = useState<'tools' | 'history'>('tools')
  const [brushSize, setBrushSize] = useState(32)
  const [viewChoice, setViewChoice] = useState<{ key: string; mode: CanvasView }>({ key: resultKey, mode: 'edit' })
  const [resultImage, setResultImage] = useState<{ key: string; width: number; height: number } | null>(null)
  const [comparePosition, setComparePosition] = useState(50)
  const [previewRect, setPreviewRect] = useState<PreviewRect | null>(null)
  const [maskCommit, setMaskCommit] = useState<MaskCommit | null>(null)
  const [objectIntent, setObjectIntent] = useState<ObjectSelectionIntent>('new')
  const [hoveredObject, setHoveredObject] = useState<ImageEditObjectMask | null>(null)
  const [keyPoint, setKeyPoint] = useState<ImageEditPoint | null>(null)
  const exportedMask = useRef<File | null>(null)
  const previousSourceKeyRef = useRef(sourceKey)

  useEffect(() => {
    currentSourceKeyRef.current = sourceKey
  }, [sourceKey])

  useEffect(() => {
    onMaskChangeRef.current = onMaskChange
    maskPendingCallback.current = onMaskPendingChange
  }, [onMaskChange, onMaskPendingChange])

  const naturalSize = loadedSourceKey === sourceKey && sourceNaturalSize.width > 0
    ? sourceNaturalSize
    : null
  const resultFailed = !!resultKey && failedResultKey === resultKey
  const viewMode = !result || resultFailed ? 'edit' : viewChoice.key === resultKey ? viewChoice.mode : 'result'
  const editing = viewMode === 'edit'
  const comparing = viewMode === 'compare'
  const readyResult = resultImage?.key === resultKey ? resultImage : null
  const showResult = !editing && !!readyResult
  const frameSize = viewMode === 'result' && readyResult ? readyResult : naturalSize
  const zoom = zoomState.sourceKey === sourceKey ? zoomState.value : 1
  const imageSize = useMemo(() => frameSize
    ? fitImageToStage(frameSize.width, frameSize.height, stageSize.width, stageSize.height)
    : { width: 0, height: 0 }, [frameSize, stageSize.height, stageSize.width])
  const hasStageImage = imageSize.width > 0 && imageSize.height > 0

  const updateStageSize = useCallback((width: number, height: number) => {
    // display:none reports zero while Gallery is open. Keep the mounted mask.
    if (width <= 0 || height <= 0) return
    setStageSize(current => current.width === width && current.height === height
      ? current
      : { width, height })
  }, [])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const observer = typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(entries => {
        const rect = entries[0]?.contentRect
        if (rect) updateStageSize(rect.width, rect.height)
      })
    observer?.observe(stage)
    if (!observer) {
      const update = () => {
        const rect = stage.getBoundingClientRect()
        updateStageSize(rect.width, rect.height)
      }
      const frame = window.requestAnimationFrame(update)
      window.addEventListener('resize', update)
      return () => {
        window.cancelAnimationFrame(frame)
        window.removeEventListener('resize', update)
      }
    }
    return () => observer.disconnect()
  }, [updateStageSize])

  useEffect(() => {
    if (previousSourceKeyRef.current === sourceKey) return
    const previousSourceKey = previousSourceKeyRef.current
    previousSourceKeyRef.current = sourceKey
    activeStrokeRef.current = null
    handPaintRef.current = []
    restoredMaskRef.current = null
    objectMasksRef.current = []
    latestMaskCommitRef.current = null
    hasMaskRef.current = false
    // A source change cancels a transient rectangle drag that cannot be derived from the new image.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setPreviewRect(null)
    const canvas = maskCanvasRef.current
    const context = canvas?.getContext('2d')
    if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height)
    if (previousSourceKey) onMaskChangeRef.current(null)
  }, [sourceKey])

  const updateMaskPending = useCallback(() => {
    maskPendingCallback.current?.(!!pendingTapRef.current || pointPendingRef.current
      || !!activeStrokeRef.current?.changed || !!latestMaskCommitRef.current)
  }, [])

  const cancelObjectTap = useCallback(() => {
    const tap = pendingTapRef.current
    if (!tap) return
    window.clearTimeout(tap.timer)
    pendingTapRef.current = null
    updateMaskPending()
  }, [updateMaskPending])

  useEffect(() => cancelObjectTap, [sourceKey, cancelObjectTap])
  useEffect(() => { if (!editing) cancelObjectTap() }, [editing, cancelObjectTap])

  const publishMask = useCallback((mask: File | null) => {
    latestMaskCommitRef.current = null
    exportedMask.current = mask
    onMaskChangeRef.current(mask)
    updateMaskPending()
  }, [updateMaskPending])

  const markMaskChanged = useCallback(() => {
    const commit = { sourceKey, sequence: ++maskSequenceRef.current }
    latestMaskCommitRef.current = commit
    updateMaskPending()
    setMaskCommit(commit)
  }, [sourceKey, updateMaskPending])

  const composeMask = useCallback((canvas: HTMLCanvasElement, context: CanvasRenderingContext2D) => {
    context.clearRect(0, 0, canvas.width, canvas.height)
    if (restoredMaskRef.current) context.putImageData(restoredMaskRef.current, 0, 0)
    context.save()
    context.imageSmoothingEnabled = false
    for (const mask of objectMasksRef.current) context.drawImage(mask.image, 0, 0, canvas.width, canvas.height)
    context.restore()
    for (const edit of handPaintRef.current) drawManualEdit(context, edit)
    hasMaskRef.current = !!restoredMaskRef.current || objectMasksRef.current.length > 0
      || handPaintRef.current.some(edit => edit.tool !== 'erase')
  }, [])

  const objectSelection = useImageEditSelection(source?.url, masks => {
    const canvas = maskCanvasRef.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context || currentSourceKeyRef.current !== sourceKey) return false
    objectMasksRef.current = masks
    composeMask(canvas, context)
    if (hasMaskRef.current) markMaskChanged()
    else publishMask(null)
    return true
  }, pending => {
    pointPendingRef.current = pending
    updateMaskPending()
  })

  useEffect(() => {
    if (!maskCommit || maskCommit.sourceKey !== sourceKey || latestMaskCommitRef.current?.sequence !== maskCommit.sequence || !naturalSize) return
    const overlay = maskCanvasRef.current
    if (!overlay || !hasMaskRef.current) return
    const exportCanvas = document.createElement('canvas')
    exportCanvas.width = naturalSize.width
    exportCanvas.height = naturalSize.height
    const context = exportCanvas.getContext('2d')
    if (!context) { publishMask(null); return }
    context.fillStyle = '#000'
    context.fillRect(0, 0, exportCanvas.width, exportCanvas.height)
    context.drawImage(overlay, 0, 0, exportCanvas.width, exportCanvas.height)
    exportCanvas.toBlob(blob => {
      if (currentSourceKeyRef.current !== maskCommit.sourceKey
        || latestMaskCommitRef.current?.sequence !== maskCommit.sequence) return
      publishMask(blob ? new File([blob], 'image-edit-mask.png', { type: 'image/png' }) : null)
    }, 'image/png')
  }, [maskCommit, naturalSize, publishMask, sourceKey])

  useEffect(() => {
    if (!hasStageImage || !naturalSize || (maskFile && maskFile === exportedMask.current) || (!maskFile && !maskUrl)) return
    const canvas = maskCanvasRef.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context) return
    const image = new Image()
    image.onload = () => {
      if (currentSourceKeyRef.current !== sourceKey) return
      const scratch = document.createElement('canvas')
      scratch.width = naturalSize.width
      scratch.height = naturalSize.height
      const scratchContext = scratch.getContext('2d', { willReadFrequently: true })
      if (!scratchContext) return
      scratchContext.drawImage(image, 0, 0, naturalSize.width, naturalSize.height)
      let imageData: ImageData
      try {
        imageData = scratchContext.getImageData(0, 0, naturalSize.width, naturalSize.height)
      } catch {
        return
      }
      const whiteOverlay = context.createImageData(naturalSize.width, naturalSize.height)
      let containsEditablePixels = false
      for (let index = 0; index < imageData.data.length; index += 4) {
        const alpha = Math.round(((imageData.data[index] + imageData.data[index + 1] + imageData.data[index + 2]) / 3)
          * (imageData.data[index + 3] / 255))
        whiteOverlay.data[index] = 255
        whiteOverlay.data[index + 1] = 255
        whiteOverlay.data[index + 2] = 255
        whiteOverlay.data[index + 3] = alpha
        if (alpha > 0) containsEditablePixels = true
      }
      restoredMaskRef.current = containsEditablePixels ? whiteOverlay : null
      composeMask(canvas, context)
    }
    image.onerror = () => undefined
    image.crossOrigin = 'anonymous'
    const fileUrl = maskFile ? URL.createObjectURL(maskFile) : undefined
    image.src = fileUrl ?? maskUrl ?? ''
    return () => {
      image.onload = null
      image.onerror = null
      if (fileUrl) URL.revokeObjectURL(fileUrl)
    }
  }, [composeMask, hasStageImage, maskFile, maskUrl, naturalSize, sourceKey])

  const handleImageLoad = (event: SyntheticEvent<HTMLImageElement>) => {
    if (currentSourceKeyRef.current !== sourceKey) return
    const { naturalWidth: width, naturalHeight: height } = event.currentTarget
    if (width <= 0 || height <= 0) return
    setSourceNaturalSize({ width, height })
    setLoadedSourceKey(sourceKey)
    setFailedSourceKey('')
    const canvas = maskCanvasRef.current
    if (canvas && (canvas.width !== width || canvas.height !== height)) {
      canvas.width = width
      canvas.height = height
      hasMaskRef.current = false
    }
  }

  const setZoom = (value: number) => {
    setZoomState({ sourceKey, value: Math.min(4, Math.max(0.5, value)) })
  }

  const mapPointer = (event: ReactPointerEvent<HTMLCanvasElement>, clampOutside = false) => {
    const bounds = frameRef.current?.getBoundingClientRect()
    if (!bounds || !naturalSize) return null
    return mapPointerToImage(
      event.clientX,
      event.clientY,
      bounds,
      naturalSize.width,
      naturalSize.height,
      clampOutside,
    )
  }

  const selectTool = (next: MaskTool) => {
    if (next !== 'object') {
      cancelObjectTap()
      objectSelection.cancel()
    }
    setHoveredObject(null)
    setKeyPoint(null)
    setTool(next)
  }

  const chooseObject = (point: ImageEditPoint, scope: ObjectSelectionScope = 'detail', intent = objectIntent) => {
    setHoveredObject(null)
    objectSelection.choose(point, intent, scope)
    if (intent !== 'new') setObjectIntent('new')
  }

  const tapObject = (point: ImageEditPoint, event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (objectIntent !== 'new') {
      cancelObjectTap()
      chooseObject(point)
      return
    }

    const previous = pendingTapRef.current
    const client = { x: event.clientX, y: event.clientY }
    const time = performance.now()
    const radius = event.pointerType === 'touch' ? 12 : 8
    const resolveTap = (tap: PendingObjectTap, scope: ObjectSelectionScope) => {
      if (pendingTapRef.current !== tap) return
      window.clearTimeout(tap.timer)
      pendingTapRef.current = null
      chooseObject(tap.point, scope, 'new')
      updateMaskPending()
    }

    if (previous && previous.pointerType === event.pointerType && time - previous.time <= doubleTapDelay
      && Math.hypot(client.x - previous.client.x, client.y - previous.client.y) <= radius) {
      resolveTap(previous, 'whole')
      return
    }
    // A tap in another place can proceed without waiting for the double-tap window.
    if (previous) resolveTap(previous, 'detail')
    const tap: PendingObjectTap = {
      point, client, time, pointerType: event.pointerType,
      timer: window.setTimeout(() => resolveTap(tap, 'detail'), doubleTapDelay),
    }
    pendingTapRef.current = tap
    updateMaskPending()
  }


  const objectKeyDown = (event: ReactKeyboardEvent<HTMLCanvasElement>) => {
    if (!allowMask || tool !== 'object' || !editing) return
    const point = keyPoint ?? { x: 0.5, y: 0.5 }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      cancelObjectTap()
      chooseObject(point, event.shiftKey ? 'whole' : 'detail')
      return
    }
    const offset = event.shiftKey ? 0.1 : 0.025
    const directions: Record<string, ImageEditPoint> = {
      ArrowLeft: { x: -offset, y: 0 }, ArrowRight: { x: offset, y: 0 },
      ArrowUp: { x: 0, y: -offset }, ArrowDown: { x: 0, y: offset },
    }
    if (!directions[event.key]) return
    event.preventDefault()
    const direction = directions[event.key]
    const next = { x: Math.max(0, Math.min(1, point.x + direction.x)), y: Math.max(0, Math.min(1, point.y + direction.y)) }
    setKeyPoint(next)
    setHoveredObject(objectSelection.previewAt(next) ?? null)
  }

  const pointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!allowMask || !editing || !naturalSize || event.button !== 0 || activeStrokeRef.current) return
    const point = mapPointer(event)
    const bounds = frameRef.current?.getBoundingClientRect()
    const context = maskCanvasRef.current?.getContext('2d')
    if (!point || !context || !bounds || bounds.width <= 0) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    const stroke: ActiveStroke = {
      sourceKey,
      pointerId: event.pointerId,
      tool,
      start: point,
      startClient: { x: event.clientX, y: event.clientY },
      points: [point],
      width: brushSize * naturalSize.width / bounds.width,
      changed: false,
    }
    activeStrokeRef.current = stroke
    setHoveredObject(null)
    setKeyPoint(null)
    if (tool === 'object') return
    stroke.changed = true
    updateMaskPending()
    if (tool === 'rectangle') {
      setPreviewRect({ sourceKey, start: point, end: point })
      return
    }
    drawBrushPoint(context, point, stroke.width, tool === 'erase')
    hasMaskRef.current = true
  }

  const pointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const stroke = activeStrokeRef.current
    if (!stroke) {
      if (tool === 'object' && editing && naturalSize && event.pointerType !== 'touch'
        && objectIntent === 'new' && objectSelection.detectedCount > 0 && !objectSelection.busy && !pendingTapRef.current) {
        const point = mapPointer(event)
        const mask = point && objectSelection.previewAt({ x: point.x / naturalSize.width, y: point.y / naturalSize.height })
        setHoveredObject(mask || null)
      }
      return
    }
    if (!naturalSize || stroke.pointerId !== event.pointerId || stroke.sourceKey !== sourceKey) return
    const point = mapPointer(event, true)
    if (!point) return
    if (stroke.tool === 'rectangle') {
      setPreviewRect({ sourceKey, start: stroke.start, end: point })
      return
    }
    const context = maskCanvasRef.current?.getContext('2d')
    if (!context) return
    if (stroke.tool === 'object') {
      if (Math.hypot(event.clientX - stroke.startClient.x, event.clientY - stroke.startClient.y) < paintThreshold) return
      stroke.tool = objectIntent === 'exclude' ? 'erase' : 'brush'
      stroke.changed = true
      cancelObjectTap()
      objectSelection.cancel()
      drawBrushPoint(context, stroke.start, stroke.width, stroke.tool === 'erase')
      updateMaskPending()
    }
    drawBrushLine(context, stroke.points.at(-1) ?? stroke.start, point, stroke.width, stroke.tool === 'erase')
    stroke.points.push(point)
    hasMaskRef.current = true
    event.preventDefault()
  }

  const finishPointer = (event: ReactPointerEvent<HTMLCanvasElement>, cancelled: boolean) => {
    const stroke = activeStrokeRef.current
    if (!stroke || stroke.pointerId !== event.pointerId) return
    activeStrokeRef.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    if (stroke.sourceKey !== sourceKey || !naturalSize) return

    if (stroke.tool === 'object') {
      if (!cancelled) tapObject({ x: stroke.start.x / naturalSize.width, y: stroke.start.y / naturalSize.height }, event)
      return
    }

    if (stroke.tool === 'rectangle') {
      const end = !cancelled && mapPointer(event, true)
      const context = maskCanvasRef.current?.getContext('2d')
      setPreviewRect(null)
      if (!end || !context) { updateMaskPending(); return }
      fillMaskRectangle(context, stroke.start, end)
      handPaintRef.current.push({ tool: 'rectangle', start: stroke.start, end })
      hasMaskRef.current = true
    } else {
      handPaintRef.current.push({ tool: stroke.tool, points: stroke.points, width: stroke.width })
    }
    markMaskChanged()
  }

  const clearMask = () => {
    cancelObjectTap()
    objectSelection.cancel()
    objectSelection.clearChoice()
    setObjectIntent('new')
    setHoveredObject(null)
    setKeyPoint(null)
    const canvas = maskCanvasRef.current
    const context = canvas?.getContext('2d')
    if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height)
    handPaintRef.current = []
    restoredMaskRef.current = null
    objectMasksRef.current = []
    hasMaskRef.current = false
    activeStrokeRef.current = null
    setPreviewRect(null)
    publishMask(null)
  }

  const sourceFailed = Boolean(sourceKey && failedSourceKey === sourceKey)
  const selectedVersion = versions.find(version => version.isSelected)
    || versions.find(version => version.isSelected === undefined && version.id === source?.id)
  const canCompare = Boolean(readyResult && naturalSize && !resultFailed)
  const preview = editing && previewRect?.sourceKey === sourceKey && naturalSize ? previewRect : null

  const showObjectTools = allowMask && tool === 'object' && editing
  const showBrushSize = allowMask && editing && (tool === 'object' || tool === 'brush' || tool === 'erase') && (compact || tool !== 'object')
  const sheetTitle = sheet === 'history' ? 'Edit history' : 'Image edit tools'
  const openSheet = (panel: typeof sheet) => {
    setSheet(panel)
    sheetRef.current?.showModal()
  }
  const closeSheet = () => sheetRef.current?.close()
  const switchView = (mode: CanvasView) => {
    closeSheet()
    cancelObjectTap()
    objectSelection.cancel()
    setHoveredObject(null)
    setKeyPoint(null)
    setViewChoice({ key: resultKey, mode })
  }
  const moveCompare = (event: ReactPointerEvent<HTMLInputElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    if (bounds.width > 0) setComparePosition(Math.max(0, Math.min(100, Math.round(100 * (event.clientX - bounds.left) / bounds.width))))
  }
  const setRefinement = (intent: 'include' | 'exclude') => {
    setObjectIntent(current => current === intent ? 'new' : intent)
    setHoveredObject(null)
    closeSheet()
  }
  const pointAction = compact ? 'Tap' : 'Click'
  const objectStatus = objectSelection.busy === 'discover' ? 'Finding regions…'
    : objectSelection.busy === 'point' ? 'Selecting region…'
      : objectIntent === 'include' ? `${pointAction} another point inside the object.`
        : objectIntent === 'exclude' ? `${pointAction} an area to leave out.`
          : compact ? '' : objectSelection.detectedCount
            ? 'Hover to preview its outline. Click for a detail, or double-click for the whole subject.'
            : 'Click for a detail, double-click for the whole subject, or drag to brush.'
  const hasObjectStatus = showObjectTools && (objectSelection.error || objectStatus)

  const clearMaskButton = allowMask && (
    <button type="button" aria-label="Clear mask" title="Clear mask" onClick={clearMask} disabled={!naturalSize || !editing}
      className={compact ? `${compactMaskToolbarButton} border-transparent hover:text-indicator-warning` : `${buttonClass} min-h-8 px-2`}>
      <Trash2 size={compact ? 18 : 14} aria-hidden="true" />
      {!compact && 'Clear mask'}
    </button>
  )
  const maskToolButtons = allowMask && (
    <div role="group" aria-label="Mask drawing tools" className={compact ? 'flex items-center gap-0.5' : 'flex items-center gap-1'}>
      {drawingTools.map(({ tool: option, label, name, title, icon: Icon }) => (
        <button key={option} type="button" aria-label={name} aria-pressed={tool === option}
          title={title} disabled={!editing || !naturalSize} onClick={() => selectTool(option)}
          className={compact
            ? `${compactMaskToolbarButton} ${tool === option ? activeButtonClass : 'border-transparent'}`
            : `${buttonClass} min-h-8 px-2 ${tool === option ? activeButtonClass : ''}`}>
          <Icon size={compact ? 18 : 15} aria-hidden="true" />
          {!compact && <span>{label}</span>}
        </button>
      ))}
      {compact && clearMaskButton}
    </div>
  )
  const brushSizeControl = showBrushSize && (
    <label className={`flex items-center gap-2 rounded-lg border border-border bg-bg-tertiary px-2 text-[11px] text-text-secondary ${compact ? 'min-h-11' : 'min-h-8'}`}>
      <span>Size</span>
      <input
        aria-label="Brush size"
        type="range"
        min={8}
        max={96}
        step={1}
        value={brushSize}
        onChange={event => setBrushSize(Number(event.currentTarget.value))}
        disabled={!editing}
        className={`min-w-0 accent-accent-blue ${compact ? 'flex-1' : 'w-28'}`}
      />
      <span className="w-8 text-right tabular-nums">{brushSize}px</span>
    </label>
  )
  const useResultButton = result && (
    <button type="button" onClick={() => { closeSheet(); onUseResult() }}
      className={`${buttonClass} border-accent-blue/40 text-accent-blue hover:border-accent-blue ${compact ? 'min-h-11' : 'min-h-8'}`}>
      <Plus size={14} aria-hidden="true" />
      Use result as source
    </button>
  )
  const zoomButtonClass = `${buttonClass} px-0 ${compact ? 'h-11 w-11' : 'min-h-8 w-8'}`
  const zoomControls = (
    <div role="group" aria-label="Canvas zoom" className="flex items-center gap-1">
      <button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => setZoom(zoom - 0.25)} disabled={!naturalSize || zoom <= 0.5} className={zoomButtonClass}>
        <ZoomOut size={15} aria-hidden="true" />
      </button>
      <span className="min-w-11 text-center text-[11px] tabular-nums text-text-secondary" aria-live="polite">
        {Math.round(zoom * 100)}%
      </span>
      <button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => setZoom(zoom + 0.25)} disabled={!naturalSize || zoom >= 4} className={zoomButtonClass}>
        <ZoomIn size={15} aria-hidden="true" />
      </button>
      <button type="button" aria-label="Fit image to stage" title="Fit image" onClick={() => { setZoom(1); closeSheet() }} disabled={!naturalSize || zoom === 1}
        className={`${buttonClass} px-2 ${compact ? 'min-h-11' : 'min-h-8'}`}>
        Fit
      </button>
    </div>
  )
  const compareButton = (
    <button type="button" aria-pressed={comparing}
      aria-label="Compare before and after" title="Compare before and after"
      disabled={!canCompare} onClick={() => switchView(comparing ? 'result' : 'compare')}
      className={compact
        ? `${compactButtonClass} min-[360px]:w-auto min-[360px]:gap-1.5 min-[360px]:px-2.5 ${comparing ? activeButtonClass : 'border-border bg-bg-tertiary'}`
        : `${buttonClass} min-h-8 px-2 ${comparing ? activeButtonClass : ''}`}>
      <Columns2 size={16} aria-hidden="true" />
      <span className={compact ? 'hidden min-[360px]:inline' : ''}>Before/After</span>
    </button>
  )
  const editMaskButton = (
    <button type="button" aria-label="Return to mask editing" title="Return to mask editing"
      onClick={() => switchView('edit')}
      className={compact ? `${compactButtonClass} border-transparent` : `${buttonClass} min-h-8 px-2`}>
      <Brush size={compact ? 18 : 15} aria-hidden="true" />
      {!compact && 'Edit mask'}
    </button>
  )
  const objectButtonClass = `${buttonClass} ${compact ? 'min-h-11' : 'min-h-8 px-2'}`
  const objectControls = showObjectTools && (
    <>
      <button type="button" disabled={!naturalSize || !!objectSelection.busy}
        onClick={() => { closeSheet(); void objectSelection.discover() }}
        className={objectButtonClass}>
        {objectSelection.busy === 'discover' ? <Loader2 size={14} className="animate-spin" aria-hidden="true" /> : <ScanSearch size={14} aria-hidden="true" />}
        Find objects
      </button>
      {objectSelection.selection && (
        <div role="group" aria-label="Refine object selection" className="flex flex-wrap gap-1">
          <button type="button" aria-pressed={objectIntent === 'include'} disabled={!!objectSelection.busy}
            onClick={() => setRefinement('include')}
            className={`${objectButtonClass} ${objectIntent === 'include' ? activeButtonClass : ''}`}>
            <Plus size={13} aria-hidden="true" /> Include point
          </button>
          <button type="button" aria-pressed={objectIntent === 'exclude'} disabled={!!objectSelection.busy}
            onClick={() => setRefinement('exclude')}
            className={`${objectButtonClass} ${objectIntent === 'exclude' ? activeButtonClass : ''}`}>
            <Minus size={13} aria-hidden="true" /> Exclude point
          </button>
          {objectSelection.selection.masks.length > 1 && (
            <button type="button" aria-label="Next object outline" disabled={!!objectSelection.busy}
              onClick={() => { setHoveredObject(null); objectSelection.nextOutline() }} className={objectButtonClass}>
              Outline {objectSelection.selection.index + 1}/{objectSelection.selection.masks.length}
            </button>
          )}
        </div>
      )}
    </>
  )
  const versionList = versions.length > 0 ? (
    <div className="flex gap-2 overflow-x-auto pb-1" role="list" aria-label="Image edit versions">
      {versions.map(version => {
        const isBase = version.isBase ?? version.id === source?.id
        const isSelected = version.isSelected ?? version.id === source?.id
        return (
          <div key={version.id} role="listitem" className="w-36 shrink-0">
            <button
              type="button"
              aria-label={`Choose ${version.label}${isBase ? ', current base' : ''}${isSelected ? ', selected' : ''}`}
              aria-pressed={isSelected}
              onClick={() => { closeSheet(); onChooseVersion(version.id) }}
              className={`group flex w-full items-center gap-2 rounded-lg border p-1.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-blue ${isSelected ? 'border-accent-blue bg-accent-blue/10' : 'border-border bg-bg-tertiary hover:bg-bg-hover'}`}
            >
              <img src={version.url} alt="" draggable={false} className="h-10 w-10 shrink-0 rounded-md bg-bg-primary object-cover" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[11px] font-medium text-text-primary">{version.label}</span>
                <span className="mt-0.5 flex flex-wrap gap-1">
                  {isBase && <span className="rounded bg-accent-blue/15 px-1 py-0.5 text-[8px] font-semibold uppercase tracking-wide text-accent-blue">Base</span>}
                  {isSelected && <span className="rounded bg-bg-active px-1 py-0.5 text-[8px] font-semibold uppercase tracking-wide text-text-secondary">Selected</span>}
                </span>
              </span>
            </button>
          </div>
        )
      })}
    </div>
  ) : (
    <p className="rounded-lg border border-dashed border-border px-3 py-2 text-xs text-text-muted">Your previous versions will appear here.</p>
  )

  return (
    <section className={`flex h-full min-h-0 w-full flex-col overflow-hidden bg-bg-secondary text-text-primary ${compact ? '' : 'rounded-xl border border-border'}`}>
      {!compact && (
        <>
          <header className="flex shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-border px-4 py-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-accent-blue/15 text-accent-blue">
                <ImagePlus size={16} aria-hidden="true" />
              </span>
              <p className="min-w-0 truncate text-sm font-medium" title={source?.label || 'No image selected'}>
                {source?.label || 'No image selected'}
              </p>
            </div>
            {useResultButton}
          </header>

          <div data-testid="image-edit-toolbar" className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border bg-bg-primary/40 px-4 py-2">
            {editing ? maskToolButtons : editMaskButton}
            {brushSizeControl}
            {clearMaskButton}
            <div className="ml-auto flex items-center gap-1">
              {zoomControls}
              {compareButton}
            </div>
          </div>

          {showObjectTools && (
            <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1.5 border-b border-border px-4 py-2">
              {objectControls}
              {objectSelection.error
                ? <span role="alert" className="text-xs text-indicator-warning">{objectSelection.error}</span>
                : <span role="status" className="text-xs text-text-muted">{objectStatus}</span>}
            </div>
          )}
        </>
      )}

      <div
        ref={stageRef}
        role="region"
        aria-label={comparing ? 'Before and after image comparison' : editing ? 'Image editing canvas' : 'Edited image preview'}
        className={`relative flex flex-1 items-center justify-center overflow-hidden bg-media-canvas ${compact ? 'min-h-0' : 'min-h-[14rem]'}`}
      >
        <svg aria-hidden="true" width="0" height="0" className="pointer-events-none absolute">
          <defs>
            <filter id={outlineId} x="-5%" y="-5%" width="110%" height="110%" colorInterpolationFilters="sRGB">
              <feGaussianBlur in="SourceAlpha" stdDeviation="0.48" result="edgeAlpha" />
              <feMorphology in="edgeAlpha" operator="dilate" radius="1.9" result="outer" />
              <feComposite in="outer" in2="edgeAlpha" operator="out" result="outerLine" />
              <feFlood floodColor="#141820" floodOpacity="0.72" result="dark" />
              <feComposite in="dark" in2="outerLine" operator="in" result="darkEdge" />
              <feMorphology in="edgeAlpha" operator="dilate" radius="1" result="inner" />
              <feComposite in="inner" in2="edgeAlpha" operator="out" result="innerLine" />
              <feFlood floodColor="#fff9ed" floodOpacity="0.96" result="light" />
              <feComposite in="light" in2="innerLine" operator="in" result="lightEdge" />
              <feFlood style={{ floodColor: 'var(--color-accent-blue)' }} floodOpacity="0.22" result="tint" />
              <feComposite in="tint" in2="SourceAlpha" operator="in" result="tintedRegion" />
              <feMerge>
                <feMergeNode in="darkEdge" />
                <feMergeNode in="lightEdge" />
                <feMergeNode in="tintedRegion" />
              </feMerge>
            </filter>
          </defs>
        </svg>

        {source?.url && (
          <img
            key={`preload:${sourceKey}`}
            src={source.url}
            alt=""
            aria-hidden="true"
            draggable={false}
            className="pointer-events-none absolute h-px w-px opacity-0"
            onLoad={handleImageLoad}
            onError={() => setFailedSourceKey(sourceKey)}
          />
        )}

        {source?.url && naturalSize && hasStageImage && !sourceFailed && (
          <div
            ref={frameRef}
            className="absolute left-1/2 top-1/2"
            style={{
              width: imageSize.width,
              height: imageSize.height,
              transform: `translate(-50%, -50%) scale(${zoom})`,
              transformOrigin: 'center center',
            }}
          >
            {result?.url && !resultFailed && (
              <img
                key={resultKey}
                src={result.url}
                alt={`Edited result: ${result.label}`}
                aria-hidden={!showResult}
                draggable={false}
                className={`pointer-events-none absolute inset-0 h-full w-full select-none object-contain ${showResult ? '' : 'invisible'}`}
                onLoad={event => setResultImage({
                  key: resultKey,
                  width: event.currentTarget.naturalWidth,
                  height: event.currentTarget.naturalHeight,
                })}
                onError={() => setFailedResultKey(resultKey)}
              />
            )}
            {(!showResult || comparing) && (
              <div className="absolute inset-0 overflow-hidden"
                style={comparing && showResult ? { clipPath: `inset(0 ${100 - comparePosition}% 0 0)` } : undefined}>
                <img
                  src={source.url}
                  alt={comparing ? `Before: ${source.label}` : source.label}
                  draggable={false}
                  className="pointer-events-none h-full w-full select-none object-fill"
                />
              </div>
            )}
            {allowMask && (
              <canvas
                key={`mask:${sourceKey}`}
                ref={maskCanvasRef}
                width={naturalSize.width}
                height={naturalSize.height}
                role="img"
                data-testid={editing && objectSelection.regionCount > 0 ? 'image-edit-object-highlight' : undefined}
                aria-label={tool === 'object'
                  ? 'Mask drawing surface. Tap a detail to add or remove it, or double-tap for the whole subject. Drag to brush. Use arrow keys, then Enter for a detail or Shift+Enter for the whole subject.'
                  : 'Mask drawing surface. Use the selected tool to draw the editable area.'}
                tabIndex={tool === 'object' && editing ? 0 : undefined}
                aria-keyshortcuts={tool === 'object' ? 'Enter Shift+Enter' : undefined}
                onFocus={() => { if (tool === 'object') setKeyPoint({ x: 0.5, y: 0.5 }) }}
                onBlur={() => { setKeyPoint(null); setHoveredObject(null) }}
                onKeyDown={objectKeyDown}
                onPointerDown={pointerDown}
                onPointerMove={pointerMove}
                onPointerLeave={() => setHoveredObject(null)}
                onPointerUp={event => finishPointer(event, false)}
                onPointerCancel={event => finishPointer(event, true)}
                onLostPointerCapture={event => finishPointer(event, true)}
                className={`absolute inset-0 h-full w-full touch-none focus-visible:outline-none ${editing ? '' : 'hidden'}`}
                style={{ filter: `url("#${outlineId}")`, cursor: tool === 'erase' ? 'cell' : 'crosshair' }}
              />
            )}
            {allowMask && editing && hoveredObject && (
              <div data-testid="image-edit-object-hover" aria-hidden="true" className="pointer-events-none absolute inset-0 bg-accent-blue/25"
                style={{ maskImage: `url(${hoveredObject.image.src})`, maskSize: '100% 100%', maskRepeat: 'no-repeat' }} />
            )}
            {tool === 'object' && editing && keyPoint && (
              <span className="pointer-events-none absolute z-10 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-accent-blue shadow-md" aria-hidden="true"
                style={{ left: `${keyPoint.x * 100}%`, top: `${keyPoint.y * 100}%` }} />
            )}
            {preview && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute border border-accent-blue bg-accent-blue/20"
                style={{
                  left: `${Math.min(preview.start.x, preview.end.x) / naturalSize.width * 100}%`,
                  top: `${Math.min(preview.start.y, preview.end.y) / naturalSize.height * 100}%`,
                  width: `${Math.max(1, Math.abs(preview.end.x - preview.start.x)) / naturalSize.width * 100}%`,
                  height: `${Math.max(1, Math.abs(preview.end.y - preview.start.y)) / naturalSize.height * 100}%`,
                }}
              />
            )}
            {comparing && showResult && (
              <>
                <input
                  aria-label="Before and after split position"
                  aria-valuetext={`${comparePosition}% before image`}
                  type="range"
                  min={0}
                  max={100}
                  value={comparePosition}
                  onChange={event => setComparePosition(Number(event.currentTarget.value))}
                  onPointerDown={event => {
                    if (event.button !== 0) return
                    event.preventDefault()
                    event.currentTarget.focus({ preventScroll: true })
                    event.currentTarget.setPointerCapture(event.pointerId)
                    moveCompare(event)
                  }}
                  onPointerMove={event => {
                    if (event.currentTarget.hasPointerCapture(event.pointerId)) moveCompare(event)
                  }}
                  className="peer absolute inset-0 z-20 m-0 w-full cursor-ew-resize touch-none opacity-0"
                  style={{ height: '100%' }}
                />
                <div aria-hidden="true"
                  className="pointer-events-none absolute inset-y-0 z-10 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_5px_rgba(0,0,0,0.85)]"
                  style={{ left: `${comparePosition}%` }} />
                <span aria-hidden="true"
                  className="pointer-events-none absolute top-1/2 z-10 grid h-9 w-9 -translate-y-1/2 -translate-x-1/2 place-items-center rounded-full border border-white/60 bg-black/65 text-white shadow-lg peer-focus-visible:ring-2 peer-focus-visible:ring-accent-blue"
                  style={{ left: `clamp(1rem,${comparePosition}%,calc(100% - 1rem))` }}>
                  <MoveHorizontal size={17} />
                </span>
                <div aria-hidden="true" className="pointer-events-none absolute inset-x-2 top-2 z-10 flex justify-between gap-2 text-[11px] font-medium text-white">
                  <span className="rounded-md bg-black/60 px-2 py-1">Before</span>
                  <span className="rounded-md bg-black/60 px-2 py-1">After</span>
                </div>
              </>
            )}
          </div>
        )}

        {!source?.url && (
          <div className="mx-auto flex max-w-sm flex-col items-center px-5 text-center">
            <span className="mb-3 grid h-12 w-12 place-items-center rounded-2xl border border-border bg-bg-secondary text-text-secondary">
              <ImagePlus size={22} aria-hidden="true" />
            </span>
            <h2 className="text-sm font-semibold text-text-primary">Choose an image to begin</h2>
            <p className="mt-1.5 text-xs leading-relaxed text-text-secondary">Choose a source in the sidecar.</p>
          </div>
        )}

        {source?.url && !naturalSize && !sourceFailed && (
          <p role="status" className="rounded-lg border border-border bg-bg-secondary/90 px-3 py-2 text-xs text-text-secondary shadow-lg">Loading source image…</p>
        )}

        {sourceFailed && (
          <div role="alert" className="mx-4 flex max-w-sm flex-col items-center rounded-xl border border-border bg-bg-secondary/95 p-5 text-center shadow-xl">
            <h2 className="text-sm font-semibold">Couldn’t load this image</h2>
            <p className="mt-1 text-xs text-text-secondary">Choose another source in the sidecar.</p>
          </div>
        )}

        {compact && hasObjectStatus && (
          <div className="pointer-events-none absolute inset-x-2 top-2 z-20 flex justify-center">
            {objectSelection.error
              ? <p role="alert" className="max-w-sm rounded-lg bg-bg-secondary/95 px-3 py-2 text-center text-xs text-indicator-warning shadow-lg">{objectSelection.error}</p>
              : <p role="status" className="max-w-sm rounded-lg bg-bg-secondary/90 px-3 py-2 text-center text-xs text-text-primary shadow-lg">{objectStatus}</p>}
          </div>
        )}

        {compact && editing && (
          <div className="pointer-events-none absolute inset-x-2 bottom-2 z-20 flex items-end justify-between gap-2">
            {canCompare && <div className="pointer-events-auto">{compareButton}</div>}
            {onDescribeEdit && (maskFile || maskUrl || objectSelection.regionCount > 0) && (
              <button type="button" onClick={onDescribeEdit}
                className={`${buttonClass} pointer-events-auto ml-auto min-h-10 border-accent-blue/60 bg-bg-secondary text-accent-blue shadow-lg`}>
                <MessageSquare size={15} aria-hidden="true" /> Describe edit
              </button>
            )}
          </div>
        )}

        {!editing && !showResult && (
          <p role="status" className="pointer-events-none absolute bottom-3 z-10 rounded-lg bg-bg-secondary/95 px-3 py-2 text-xs text-text-primary shadow-lg">Loading result…</p>
        )}

        {resultFailed && (
          <p role="alert" className="absolute bottom-16 left-1/2 z-20 -translate-x-1/2 rounded-lg border border-border bg-bg-secondary/95 px-3 py-2 text-xs text-text-primary shadow-lg">Couldn’t load the result preview.</p>
        )}
      </div>

      {compact ? (
        <>
          <div data-testid="image-edit-toolbar"
            className="flex shrink-0 items-center justify-between gap-1 border-t border-border bg-bg-secondary px-1.5 pt-1 pb-[max(0.25rem,env(safe-area-inset-bottom))]">
            {editing ? maskToolButtons : (
              <div className="flex items-center gap-0.5">
                {compareButton}
                {editMaskButton}
                <button type="button" aria-label="Use result as source" title="Edit this result"
                  disabled={!canCompare} onClick={onUseResult}
                  className={`${compactButtonClass} border-transparent text-accent-blue min-[400px]:w-auto min-[400px]:gap-1.5 min-[400px]:px-2`}>
                  <WandSparkles size={18} aria-hidden="true" />
                  <span className="hidden min-[400px]:inline">Edit result</span>
                </button>
              </div>
            )}
            <div className="ml-auto flex shrink-0 items-center gap-0.5">
              {onShowGallery && (
                <button type="button" aria-label="Back to Gallery" title="Back to Gallery" onClick={onShowGallery}
                  className={`${compactMaskToolbarButton} border-transparent`}>
                  <Images size={18} aria-hidden="true" />
                </button>
              )}
              <button type="button" aria-label="Edit history" title="Edit history" aria-haspopup="dialog" onClick={() => openSheet('history')}
                className={`${compactMaskToolbarButton} border-transparent`}>
                <History size={18} aria-hidden="true" />
              </button>
              <button type="button" aria-label="Image edit tools" title="Image edit tools" aria-haspopup="dialog" onClick={() => openSheet('tools')}
                className={`${compactMaskToolbarButton} border-border bg-bg-tertiary`}>
                <Ellipsis size={18} aria-hidden="true" />
              </button>
            </div>
          </div>

          <dialog ref={sheetRef} aria-labelledby="image-edit-sheet-title"
            onClick={event => { if (event.target === event.currentTarget) closeSheet() }}
            className="fixed inset-x-0 top-auto bottom-0 mx-auto mb-0 w-full max-w-lg max-h-[min(32rem,calc(100dvh-1rem))] overflow-hidden rounded-t-2xl border border-border bg-bg-secondary p-0 text-text-primary shadow-2xl backdrop:bg-black/35">
            <div className="flex max-h-[min(32rem,calc(100dvh-1rem))] flex-col">
              <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-4 py-1">
                <h2 id="image-edit-sheet-title" className="text-sm font-semibold">{sheetTitle}</h2>
                <button type="button" aria-label={`Close ${sheetTitle.toLowerCase()}`} onClick={closeSheet}
                  className={`${compactButtonClass} border-transparent`}>
                  <X size={18} aria-hidden="true" />
                </button>
              </div>
              <div className="min-h-0 space-y-3 overflow-y-auto overscroll-contain px-4 pt-3 pb-[max(1rem,env(safe-area-inset-bottom))]">
                {sheet === 'history' ? versionList : (
                  <>
                    {brushSizeControl}
                    {showObjectTools && (
                      <div className="space-y-2">
                        <p className="text-xs text-text-secondary">Tap for a detail. Double-tap for the whole subject.</p>
                        <div className="flex flex-wrap items-center gap-1.5">{objectControls}</div>
                      </div>
                    )}
                    <div className="flex flex-wrap items-center gap-1.5">
                      {zoomControls}
                      {useResultButton}
                    </div>
                  </>
                )}
              </div>
            </div>
          </dialog>
        </>
      ) : (
        <footer className="shrink-0 border-t border-border bg-bg-primary/35 px-4 py-2.5">
          <div className="mb-2 flex items-center justify-between gap-3">
            <div>
              <h2 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-text-secondary">Edit history</h2>
              <p className="mt-0.5 text-[10px] text-text-muted">Choose a version to continue from it.</p>
            </div>
            {selectedVersion && <span className="max-w-[45%] truncate text-[10px] text-text-muted">Selected: {selectedVersion.label}</span>}
          </div>
          {versionList}
        </footer>
      )}
    </section>
  )
}
